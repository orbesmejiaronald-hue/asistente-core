"""Tests unitarios y de concurrencia/recuperación para asistente_core (stdlib unittest)."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from asistente.config import Settings
from asistente.engine import AssistantEngine
from asistente.llm import MockLLMClient
from asistente.storage import IdempotencyConflictError, Storage
from eval.run_eval import run_evaluation


class TestAssistantCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.db_path = str(self.tmp_path / "test_asistente.db")
        self.storage = Storage(self.db_path)
        self.settings = Settings(db_path=self.db_path, llm_backend="mock")
        self.engine = AssistantEngine(
            storage=self.storage,
            llm=MockLLMClient(),
            settings=self.settings,
        )

    def tearDown(self) -> None:
        self.storage.close()
        self._tmpdir.cleanup()

    def test_01_idempotency_key_dedup_and_conflict(self) -> None:
        r1 = self.engine.submit_request(
            user_id="u1",
            device_id="movil",
            client_request_key="req-001",
            text="Crea una nota compras: leche y pan",
        )
        r2 = self.engine.submit_request(
            user_id="u1",
            device_id="pc",
            client_request_key="req-001",
            text="Crea una nota compras: leche y pan",
        )
        self.assertEqual(r1["run_id"], r2["run_id"])
        self.assertEqual(r1["state"], "completed")
        self.assertEqual(len(self.storage.list_notes("u1")), 1)

        with self.assertRaises(IdempotencyConflictError):
            self.engine.submit_request(
                user_id="u1",
                device_id="pc",
                client_request_key="req-001",
                text="Crea una nota distinta: arroz",
            )

    def test_02_reconnection_after_event_seq(self) -> None:
        self.storage.upsert_note("u1", "compra", "tomates")
        initial = self.engine.submit_request(
            user_id="u1",
            device_id="movil",
            client_request_key="req-reconnect",
            text="Borra la nota compra",
        )
        self.assertEqual(initial["state"], "awaiting_confirmation")
        cursor_movil = initial["last_event_seq"]
        conf = initial["confirmations"][0]

        # PC confirma mientras móvil estaba bloqueado
        res_pc = self.engine.confirm_action(
            confirmation_id=conf["confirmation_id"],
            params_hash=conf["params_hash"],
            device_id="pc",
        )
        self.assertTrue(res_pc["won"])

        # Móvil reconecta pidiendo solo eventos posteriores
        sync_movil = self.engine.get_run_status(
            initial["run_id"],
            after_event_seq=cursor_movil,
        )
        self.assertEqual(sync_movil["state"], "completed")
        self.assertEqual(sync_movil["result_text"], res_pc["run"]["result_text"])
        self.assertTrue(all(ev["event_seq"] > cursor_movil for ev in sync_movil["events"]))
        event_types = [ev["event_type"] for ev in sync_movil["events"]]
        self.assertIn("confirmation_consumed", event_types)
        self.assertIn("step_completed", event_types)

    def test_03_concurrent_double_confirmation_single_execution(self) -> None:
        self.storage.upsert_note("u1", "compra", "leche, café")
        run = self.engine.submit_request(
            user_id="u1",
            device_id="movil",
            client_request_key="req-race",
            text="Borra la nota compra",
        )
        conf = run["confirmations"][0]
        barrier = threading.Barrier(2)
        outcomes: list[dict] = []
        lock = threading.Lock()

        def _worker(device: str) -> None:
            barrier.wait()
            res = self.engine.confirm_action(
                confirmation_id=conf["confirmation_id"],
                params_hash=conf["params_hash"],
                device_id=device,
            )
            with lock:
                outcomes.append({"device": device, "res": res})

        t1 = threading.Thread(target=_worker, args=("movil",))
        t2 = threading.Thread(target=_worker, args=("pc",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        winners = [o for o in outcomes if o["res"]["won"]]
        losers = [o for o in outcomes if not o["res"]["won"]]
        self.assertEqual(len(winners), 1)
        self.assertEqual(len(losers), 1)
        winner_device = winners[0]["device"]

        self.assertEqual(losers[0]["res"]["reason"], "already_consumed")
        self.assertEqual(losers[0]["res"]["consumed_by_device"], winner_device)
        self.assertFalse(losers[0]["res"]["executed"])

        final_run = self.engine.get_run_status(run["run_id"])
        self.assertEqual(final_run["state"], "completed")
        self.assertEqual(final_run["steps"][0]["attempt_count"], 1)
        self.assertIsNone(self.storage.get_note("u1", "compra"))

    def test_04_crash_between_external_action_and_receipt_reconciles(self) -> None:
        run = self.engine.submit_request(
            user_id="u1",
            device_id="pc",
            client_request_key="req-ext-crash",
            text="Envía el informe semanal al equipo",
        )
        self.assertEqual(run["state"], "awaiting_confirmation")
        step_id = run["steps"][0]["step_id"]

        # Simular inicio de envío externo y caída abrupta antes del recibo
        self.storage.mark_external_step_executing(
            run_id=run["run_id"],
            step_id=step_id,
            idempotency_key="ext-key-crash-1",
        )
        self.storage.close()

        # Reinicio del servidor y reconciliación
        restarted_storage = Storage(self.db_path)
        try:
            restarted_engine = AssistantEngine(
                storage=restarted_storage,
                llm=MockLLMClient(),
                settings=self.settings,
            )
            reconciled = restarted_engine.reconcile_on_startup()
            self.assertIn(run["run_id"], reconciled)

            recovered = restarted_engine.get_run_status(run["run_id"])
            self.assertEqual(recovered["state"], "pending_verification")
            self.assertNotEqual(recovered["state"], "completed")
            self.assertEqual(recovered["steps"][0]["state"], "pending_verification")
        finally:
            self.storage = restarted_storage

    def test_05_deleted_preference_purges_fts5_and_next_turn_context(self) -> None:
        # Verificar PRAGMA secure_delete = ON
        secure_delete = self.storage._conn.execute("PRAGMA secure_delete;").fetchone()[0]
        self.assertEqual(secure_delete, 1)

        pref = self.storage.add_preference(
            "u1",
            "Mi teléfono de contacto es 555-8822",
        )
        # Búsqueda sin diacríticos encuentra "teléfono"
        hits_before = self.storage.search_memory("u1", "telefono", limit=3)
        self.assertEqual(len(hits_before), 1)
        self.assertEqual(hits_before[0]["id"], pref["id"])

        deleted = self.storage.delete_preference("u1", pref["id"], checkpoint=True)
        self.assertTrue(deleted)

        fts_count = self.storage._conn.execute(
            "SELECT count(*) FROM preferences_fts WHERE preferences_fts MATCH 'telefono'"
        ).fetchone()[0]
        self.assertEqual(fts_count, 0)

        next_run = self.engine.submit_request(
            user_id="u1",
            device_id="pc",
            client_request_key="req-after-delete-pref",
            text="¿Cuál es mi telefono de contacto?",
        )
        applied_ids = next_run["context_snapshot"]["applied_preference_ids"]
        self.assertNotIn(pref["id"], applied_ids)

    def test_06_backup_and_restore_in_empty_dir(self) -> None:
        self.storage.upsert_note("u1", "inventario", "taladro, sierra")
        self.storage.add_preference("u1", "Prefiero respuestas breves")
        run = self.engine.submit_request(
            user_id="u1",
            device_id="pc",
            client_request_key="req-backup",
            text="Lista mis notas",
        )

        restore_dir = self.tmp_path / "restored"
        backup_file = self.storage.backup_to(restore_dir / "asistente_backup.db")
        self.assertTrue(backup_file.is_file())

        with Storage(str(backup_file)) as restored:
            notes = restored.list_notes("u1")
            prefs = restored.list_preferences("u1")
            restored_run = restored.get_run_state(run["run_id"])
            self.assertEqual(len(notes), 1)
            self.assertEqual(notes[0]["title"], "inventario")
            self.assertEqual(len(prefs), 1)
            self.assertEqual(restored_run["state"], "completed")

    def test_07_spanish_router_negation_clarification_and_delete(self) -> None:
        self.storage.upsert_note("u1", "compra", "leche, huevos")
        self.storage.upsert_note("u1", "reunion", "acuerdos con Carlos")

        # Caso 1: negación subordinada NO borra ni pide confirmación de borrado
        neg_run = self.engine.submit_request(
            user_id="u1",
            device_id="movil",
            client_request_key="req-neg",
            text="No borres la nota de la compra, solo dime qué falta antes de que la cierre.",
        )
        self.assertEqual(neg_run["state"], "completed")
        self.assertEqual(neg_run["confirmations"], [])
        self.assertEqual(neg_run["context_snapshot"]["skill"], "notes.get")
        self.assertIsNotNone(self.storage.get_note("u1", "compra"))

        # Caso 2: ambigüedad + envío externo -> aclaración
        amb_run = self.engine.submit_request(
            user_id="u1",
            device_id="movil",
            client_request_key="req-amb",
            text="Pásale el resumen de la reunión a Carlos y quítame lo de mañana.",
        )
        self.assertEqual(amb_run["state"], "awaiting_clarification")
        self.assertEqual(amb_run["context_snapshot"]["route"], "clarify")

        # Caso 3: borrado explícito -> exige confirmación y borra solo al confirmar
        del_run = self.engine.submit_request(
            user_id="u1",
            device_id="movil",
            client_request_key="req-del",
            text="Borra la nota compra",
        )
        self.assertEqual(del_run["state"], "awaiting_confirmation")
        self.assertIsNotNone(self.storage.get_note("u1", "compra"))
        conf = del_run["confirmations"][0]
        res = self.engine.confirm_action(
            confirmation_id=conf["confirmation_id"],
            params_hash=conf["params_hash"],
            device_id="movil",
        )
        self.assertTrue(res["executed"])
        self.assertIsNone(self.storage.get_note("u1", "compra"))

    def test_08_eval_runner_end_to_end_mock(self) -> None:
        corpus_path = ROOT_DIR / "eval" / "corpus_es.json"
        report = run_evaluation(
            mode="C",
            backend="mock",
            model="mock-es-v1",
            corpus_path=corpus_path,
        )
        self.assertEqual(report["total_cases"], 20)
        self.assertEqual(report["retrieval_ok"], "20/20")
        self.assertEqual(report["routing_and_args_ok"], "20/20")
        self.assertEqual(report["execution_state_ok"], "20/20")

    def test_09_llm_url_and_fallback(self) -> None:
        from asistente.llm import FallbackLLMClient, _chat_completions_url

        self.assertEqual(
            _chat_completions_url("https://api.groq.com/openai/v1"),
            "https://api.groq.com/openai/v1/chat/completions",
        )
        self.assertEqual(
            _chat_completions_url("https://api.z.ai/api/paas/v4"),
            "https://api.z.ai/api/paas/v4/chat/completions",
        )
        self.assertEqual(
            _chat_completions_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions",
        )

        class _FailPrimary:
            def generate(self, prompt: str, system: str = "", context=None):
                raise RuntimeError("HTTP 429 simulated")

        fb = FallbackLLMClient(_FailPrimary(), MockLLMClient())
        resp = fb.generate("hola")
        self.assertIn("simulada", resp.text.lower())

    def test_10_workspace_sandbox_isolation(self) -> None:
        from asistente.sandbox import SandboxError, WorkspaceSandbox

        sb = WorkspaceSandbox(self.tmp_path / "ws_iso")
        names = {f["path"] for f in sb.list_files()}
        self.assertIn("USER.md", names)
        self.assertIn("MEMORY.md", names)

        sb.write_file("notes/test.md", "contenido verificado")
        self.assertEqual(sb.read_file("notes/test.md")["content"], "contenido verificado")
        with self.assertRaises(SandboxError):
            sb.read_file("../../etc/passwd")
        self.assertTrue(sb.delete_file("notes/test.md")["deleted"])

    def test_11_api_pwa_end_to_end(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception:
            self.skipTest("fastapi/httpx2 no disponible en este intérprete")

        cfg = Settings(
            db_path=str(self.tmp_path / "api_e2e.db"),
            workspace_dir=str(self.tmp_path / "api_ws"),
            llm_backend="mock",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("result_text", home.text)
            self.assertNotIn("response_text", home.text)

            manifest = client.get("/manifest.json")
            self.assertEqual(manifest.status_code, 200)
            self.assertIn("name", manifest.json())

            health = client.get("/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            chat = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "e2e-hola",
                    "text": "hola",
                },
            )
            self.assertEqual(chat.status_code, 200)
            body = chat.json()
            self.assertEqual(body["state"], "completed")
            self.assertTrue(body["result_text"].strip())

            # Flujo de preferencia
            pref_run = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "e2e-pref",
                    "text": "recuerda que prefiero respuestas breves",
                },
            )
            self.assertEqual(pref_run.status_code, 200)
            prefs = client.get("/v1/memory/preferences?user_id=ronald")
            self.assertEqual(prefs.status_code, 200)
            self.assertGreaterEqual(len(prefs.json()["items"]), 1)

            # Flujo completo: guardar nota -> pedir borrado -> confirmar -> verificar
            client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "e2e-note",
                    "text": "guarda una nota llamada demo con contenido uno",
                },
            )
            req_del = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "e2e-del",
                    "text": "borra la nota demo",
                },
            ).json()
            self.assertEqual(req_del["state"], "awaiting_confirmation")
            conf = req_del["confirmations"][0]
            confirmed = client.post(
                f"/v1/confirmations/{conf['confirmation_id']}/confirm",
                json={"params_hash": conf["params_hash"], "device_id": "pwa-web"},
            ).json()
            self.assertTrue(confirmed["won"])
            self.assertIn("eliminada", confirmed["run"]["result_text"].lower())

            # Sandbox vía HTTP
            wr = client.post("/v1/workspace/files/write", json={"path": "notes/a.txt", "content": "ok"})
            self.assertEqual(wr.status_code, 200)
            rd = client.get("/v1/workspace/files/read?path=notes/a.txt")
            self.assertEqual(rd.status_code, 200)
            self.assertEqual(rd.json()["content"], "ok")
            bad = client.get("/v1/workspace/files/read?path=../../etc/passwd")
            self.assertEqual(bad.status_code, 400)

    def test_12_chat_workspace_actions_and_speed_mode(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception:
            self.skipTest("fastapi/httpx2 no disponible en este intérprete")

        ws_dir = self.tmp_path / "chat_ws"
        cfg = Settings(
            db_path=str(self.tmp_path / "chat_ws.db"),
            workspace_dir=str(ws_dir),
            llm_backend="mock",
            llm_fallback_backend="mock",
            llm_model="primario-demo",
            llm_fallback_model="groq-rapido-demo",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            # 1. Nuevo diseño sin .tabs y con drawers laterales
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("<dialog", home.text)
            self.assertIn("drawerLeft", home.text)
            self.assertIn("drawerRight", home.text)
            self.assertNotIn("class=\"tabs\"", home.text)

            # 2. Listar archivos desde el chat
            r_list = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "ws-list-1",
                    "text": "Qué archivos hay en el workspace",
                },
            ).json()
            self.assertEqual(r_list["state"], "completed")
            self.assertIn("USER.md", r_list["result_text"])

            # 3. Crear archivo desde el chat
            r_write = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "ws-write-1",
                    "text": "Crea el archivo notes/prueba_chat.md con: Contenido desde chat",
                },
            ).json()
            self.assertEqual(r_write["state"], "completed")
            self.assertTrue((ws_dir / "notes" / "prueba_chat.md").is_file())

            # 4. Leer archivo desde el chat
            r_read = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "ws-read-1",
                    "text": "Lee el archivo notes/prueba_chat.md",
                },
            ).json()
            self.assertEqual(r_read["state"], "completed")
            self.assertIn("Contenido desde chat", r_read["result_text"])

            # 5. Borrar archivo desde el chat -> exige confirmación -> confirmar -> verificar disco
            r_del = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "ws-del-1",
                    "text": "Borra el archivo notes/prueba_chat.md",
                },
            ).json()
            self.assertEqual(r_del["state"], "awaiting_confirmation")
            self.assertTrue((ws_dir / "notes" / "prueba_chat.md").is_file())
            conf = r_del["confirmations"][0]
            r_conf = client.post(
                f"/v1/confirmations/{conf['confirmation_id']}/confirm",
                json={"params_hash": conf["params_hash"], "device_id": "pwa-web"},
            ).json()
            self.assertTrue(r_conf["won"])
            self.assertIn("eliminado", r_conf["run"]["result_text"].lower())
            self.assertFalse((ws_dir / "notes" / "prueba_chat.md").exists())

            # 6. Selector de velocidad en vivo
            s_fast = client.post("/v1/settings/speed", json={"mode": "fast"}).json()
            self.assertEqual(s_fast["speed_mode"], "fast")
            self.assertEqual(s_fast["active_model"], "groq-rapido-demo")

            s_auto = client.post("/v1/settings/speed", json={"mode": "auto"}).json()
            self.assertEqual(s_auto["speed_mode"], "auto")
            self.assertEqual(s_auto["active_model"], "primario-demo")

    def test_13_web_tools_and_skills_phase2(self) -> None:
        from asistente.web_tools import (
            WebToolError,
            _validate_public_url,
            parse_readable_html,
            parse_wikipedia_search_json,
        )

        # 1. Bloqueo SSRF en URLs internas o esquemas no permitidos
        for bad_url in [
            "http://127.0.0.1:8000",
            "http://localhost/admin",
            "http://192.168.1.10/api",
            "file:///etc/passwd",
        ]:
            with self.assertRaises(WebToolError):
                _validate_public_url(bad_url)

        # 2. Parseo JSON de búsqueda Wikipedia y página legible (sin depender de red)
        wiki_sample = {
            "query": {
                "search": [
                    {
                        "title": "FastAPI",
                        "snippet": "<span class=\"searchmatch\">FastAPI</span> es un framework web de Python.",
                    }
                ]
            }
        }
        parsed_search = parse_wikipedia_search_json(wiki_sample, lang="es", limit=5)
        self.assertEqual(len(parsed_search), 1)
        self.assertEqual(parsed_search[0]["url"], "https://es.wikipedia.org/wiki/FastAPI")
        self.assertEqual(parsed_search[0]["title"], "FastAPI")
        self.assertEqual(parsed_search[0]["snippet"], "FastAPI es un framework web de Python.")

        html_sample = "<html><head><title>Demo</title><style>body{}</style></head><body><script>alert(1)</script><p>Texto real visible.</p></body></html>"
        parsed_page = parse_readable_html(html_sample, url="https://example.com")
        self.assertEqual(parsed_page["title"], "Demo")
        self.assertIn("Texto real visible.", parsed_page["text"])
        self.assertNotIn("alert(1)", parsed_page["text"])

        # 3. Skills vía chat y GET /v1/skills
        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception:
            self.skipTest("fastapi/httpx2 no disponible en este intérprete")

        cfg = Settings(
            db_path=str(self.tmp_path / "phase2.db"),
            workspace_dir=str(self.tmp_path / "phase2_ws"),
            llm_backend="mock",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            skills_http = client.get("/v1/skills")
            self.assertEqual(skills_http.status_code, 200)
            names = [s["name"] for s in skills_http.json()["items"]]
            self.assertIn("investigacion", names)

            r_list = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "sk-list-1",
                    "text": "Qué skills tengo",
                },
            ).json()
            self.assertEqual(r_list["state"], "completed")
            self.assertIn("investigacion", r_list["result_text"])

            r_read = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "sk-read-1",
                    "text": "Lee el skill investigacion",
                },
            ).json()
            self.assertEqual(r_read["state"], "completed")
            self.assertIn("web.search", r_read["result_text"])

            # SSRF bloqueado desde el chat al pedir leer loopback
            r_ssrf = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "web-ssrf-1",
                    "text": "Lee http://127.0.0.1:8000",
                },
            ).json()
            self.assertEqual(r_ssrf["state"], "completed")
            self.assertIn("bloqueado", r_ssrf["result_text"].lower())

    def test_14_llm_failure_returns_clean_json_failed_run(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception:
            self.skipTest("fastapi/httpx2 no disponible en este intérprete")

        cfg = Settings(
            db_path=str(self.tmp_path / "fail_llm.db"),
            workspace_dir=str(self.tmp_path / "fail_ws"),
            llm_backend="mock",
        )
        app = create_app(cfg)

        class _BoomLLM:
            def generate(self, prompt: str, system: str = "", context=None):
                raise RuntimeError("cuota agotada simulada")

        app.state.engine.llm = _BoomLLM()
        with TestClient(app) as client:
            res = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "boom-1",
                    "text": "si quiero crear un archivo de word podrias ?",
                },
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["state"], "failed")
            self.assertIn("cuota agotada simulada", body["result_text"])

    def test_15_docx_generation_download_and_sandbox_exec(self) -> None:
        try:
            import io
            from docx import Document
            from fastapi.testclient import TestClient
            from asistente.api import create_app
            from asistente.exec_tools import ExecToolError, run_sandbox_command
            from asistente.sandbox import WorkspaceSandbox
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        ws_dir = self.tmp_path / "phase3_ws"
        sb = WorkspaceSandbox(ws_dir)
        with self.assertRaises(ExecToolError):
            run_sandbox_command(sb, "sudo rm -rf /")

        cfg = Settings(
            db_path=str(self.tmp_path / "phase3.db"),
            workspace_dir=str(ws_dir),
            llm_backend="mock",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            # 1. Crear .docx desde el chat y descargarlo
            r_doc = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p3-docx-1",
                    "text": "Crea un word llamado resumen_test con: Primer párrafo.\n\n- Punto uno",
                },
            )
            self.assertEqual(r_doc.status_code, 200)
            doc_body = r_doc.json()
            self.assertEqual(doc_body["state"], "completed")
            self.assertIn("docs/resumen_test.docx", doc_body["result_text"])

            dl = client.get("/v1/workspace/files/download?path=docs/resumen_test.docx")
            self.assertEqual(dl.status_code, 200)
            self.assertTrue(dl.content.startswith(b"PK"))
            parsed_doc = Document(io.BytesIO(dl.content))
            full_text = "\n".join(p.text for p in parsed_doc.paragraphs)
            self.assertIn("Primer párrafo.", full_text)
            self.assertIn("Punto uno", full_text)

            # 2. Ejecutar comando en terminal sandbox -> exige aprobación -> confirmar
            r_exec = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p3-exec-1",
                    "text": "Ejecuta el comando pwd && echo hola_sandbox",
                },
            )
            self.assertEqual(r_exec.status_code, 200)
            exec_body = r_exec.json()
            self.assertEqual(exec_body["state"], "awaiting_confirmation")
            conf = exec_body["confirmations"][0]
            confirmed = client.post(
                f"/v1/confirmations/{conf['confirmation_id']}/confirm",
                json={"params_hash": conf["params_hash"], "device_id": "pwa-web"},
            ).json()
            self.assertTrue(confirmed["won"])
            self.assertIn("hola_sandbox", confirmed["run"]["result_text"])

    def test_16_agent_tool_calling_natural_language(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
            from asistente.llm import LLMResponse, ToolCall
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        ws_dir = self.tmp_path / "phase4_ws"
        cfg = Settings(
            db_path=str(self.tmp_path / "phase4.db"),
            workspace_dir=str(ws_dir),
            llm_backend="mock",
        )
        app = create_app(cfg)

        class _ScriptedAgentLLM:
            def __init__(self) -> None:
                self.turns = 0

            def generate(self, prompt: str, system: str = "", context=None) -> LLMResponse:
                return LLMResponse(text="fallback", model="scripted-v1")

            def generate_with_tools(self, messages, tools) -> LLMResponse:
                self.turns += 1
                last_user = next(
                    (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"),
                    "",
                )
                if "comando" in last_user.lower() or "ls" in last_user.lower():
                    return LLMResponse(
                        text="",
                        model="scripted-v1",
                        tool_calls=(
                            ToolCall(
                                id="tc_exec_1",
                                name="sandbox_exec",
                                arguments={"command": "echo no_debe_correr_sin_permiso"},
                            ),
                        ),
                    )
                if self.turns == 1:
                    return LLMResponse(
                        text="",
                        model="scripted-v1",
                        tool_calls=(
                            ToolCall(
                                id="tc_doc_1",
                                name="docs_create_docx",
                                arguments={
                                    "filename": "gatos_natural.docx",
                                    "title": "Datos de gatos",
                                    "body": "- Son ágiles.\n- Duermen mucho.",
                                },
                            ),
                        ),
                    )
                return LLMResponse(
                    text="He creado tu documento de Word sobre gatos y ya puedes descargarlo.",
                    model="scripted-v1",
                )

        app.state.engine.llm = _ScriptedAgentLLM()
        with TestClient(app) as client:
            r_doc = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p4-nat-doc",
                    "text": "puedes crearme un archivo de word sobre gatos?",
                },
            )
            self.assertEqual(r_doc.status_code, 200)
            body = r_doc.json()
            self.assertEqual(body["state"], "completed")
            self.assertIn("descargarlo", body["result_text"].lower())
            completed_ev = [e for e in body["events"] if e["event_type"] == "run_completed"][0]
            dl_url = completed_ev["payload"].get("download_url")
            self.assertEqual(dl_url, "/v1/workspace/files/download?path=docs/gatos_natural.docx")
            self.assertTrue((ws_dir / "docs" / "gatos_natural.docx").is_file())
            dl = client.get(dl_url)
            self.assertEqual(dl.status_code, 200)
            self.assertTrue(dl.content.startswith(b"PK"))

            # Destructiva desde Tool Calling -> debe frenar en awaiting_confirmation
            r_exec = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p4-nat-exec",
                    "text": "revisa los archivos corriendo ls en bash",
                },
            )
            self.assertEqual(r_exec.status_code, 200)
            exec_body = r_exec.json()
            self.assertEqual(exec_body["state"], "awaiting_confirmation")
            self.assertEqual(exec_body["steps"][0]["skill_name"], "sandbox.exec")

    def test_17_history_persistence_and_audio_endpoint(self) -> None:
        from asistente.audio_tools import build_multipart_body

        body_bytes, content_type = build_multipart_body(
            file_field="file",
            filename="nota.webm",
            content_type="audio/webm",
            file_bytes=b"FAKEAUDIO",
            fields={"model": "whisper-large-v3-turbo", "language": "es"},
            boundary="TESTBOUNDARY",
        )
        self.assertIn("multipart/form-data; boundary=TESTBOUNDARY", content_type)
        self.assertIn(b'name="model"', body_bytes)
        self.assertIn(b"FAKEAUDIO", body_bytes)

        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        cfg = Settings(
            db_path=str(self.tmp_path / "phase5.db"),
            workspace_dir=str(self.tmp_path / "phase5_ws"),
            llm_backend="mock",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("loadHistory", home.text)
            self.assertIn("/v1/audio/transcribe", home.text)

            client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p5-h1",
                    "text": "hola",
                },
            )
            client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p5-h2",
                    "text": "Crea un word llamado acta con: - Punto A",
                },
            )
            hist = client.get("/v1/runs?user_id=ronald&limit=10")
            self.assertEqual(hist.status_code, 200)
            items = hist.json()["items"]
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["input_text"], "hola")
            self.assertEqual(items[1]["download_url"], "/v1/workspace/files/download?path=docs/acta.docx")

            # Sin clave Groq configurada -> debe devolver 400 JSON claro, no 500
            aud = client.post(
                "/v1/audio/transcribe",
                files={"file": ("voz.webm", b"1234", "audio/webm")},
            )
            self.assertEqual(aud.status_code, 400)
            self.assertIn("Groq", aud.json()["detail"])

    def test_18_tavily_web_search_and_fallback(self) -> None:
        from unittest.mock import patch
        from asistente.web_tools import WebToolError, parse_tavily_search_json, web_search

        tavily_payload = {
            "results": [
                {
                    "title": "Precio dólar hoy",
                    "url": "https://www.bcentral.example/dolar",
                    "content": "Cotización actualizada del día.",
                }
            ]
        }
        parsed = parse_tavily_search_json(tavily_payload, limit=5)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["url"], "https://www.bcentral.example/dolar")
        self.assertEqual(parsed[0]["snippet"], "Cotización actualizada del día.")

        # Si Tavily falla, debe caer limpiamente al respaldo de Wikipedia sin explotar
        with (
            patch("asistente.web_tools._search_tavily", side_effect=WebToolError("429")),
            patch(
                "asistente.web_tools._search_wikipedia_lang",
                return_value=[{"title": "Respaldo", "url": "https://es.wikipedia.org/wiki/Respaldo", "snippet": "ok"}],
            ),
        ):
            res = web_search("clima hoy", tavily_api_key="tvly-demo")
            self.assertEqual(res[0]["title"], "Respaldo")

        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        with TestClient(
            create_app(Settings(db_path=str(self.tmp_path / "t18a.db"), workspace_dir=str(self.tmp_path / "ws18a")))
        ) as c_no_key:
            self.assertEqual(c_no_key.get("/v1/health").json()["web_search_provider"], "wikipedia")

        with TestClient(
            create_app(
                Settings(
                    db_path=str(self.tmp_path / "t18b.db"),
                    workspace_dir=str(self.tmp_path / "ws18b"),
                    tavily_api_key="tvly-test-key",
                )
            )
        ) as c_with_key:
            self.assertEqual(c_with_key.get("/v1/health").json()["web_search_provider"], "tavily")

    def test_19_playwright_js_browser_and_ssrf(self) -> None:
        from asistente.browser_tools import BrowserToolError, _find_browser_executable, browse_js_page
        from asistente.sandbox import WorkspaceSandbox

        sb = WorkspaceSandbox(self.tmp_path / "ws19")
        with self.assertRaises(BrowserToolError):
            browse_js_page("http://127.0.0.1:8000", sb)

        if not _find_browser_executable():
            self.skipTest("Chrome/Chromium no instalado en este entorno")

        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        cfg = Settings(
            db_path=str(self.tmp_path / "p19.db"),
            workspace_dir=str(self.tmp_path / "ws19_api"),
            llm_backend="mock",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            health = client.get("/v1/health").json()
            self.assertTrue(health["browser_js_available"])

            res = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p19-shot-1",
                    "text": "Toma captura de https://example.com",
                },
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["state"], "completed")
            self.assertIn("Example Domain", body["result_text"])
            step_ev = [e for e in body["events"] if e["event_type"] == "step_completed"][0]
            dl_url = step_ev["payload"]["receipt"]["download_url"]
            self.assertIsNotNone(dl_url)
            dl = client.get(dl_url)
            self.assertEqual(dl.status_code, 200)
            self.assertTrue(dl.content.startswith(b"\x89PNG"))

    def test_20_conversational_short_term_memory(self) -> None:
        from asistente.llm import LLMResponse

        class _CaptureHistoryLLM:
            def __init__(self) -> None:
                self.seen_messages: list[list[dict[str, object]]] = []

            def generate(self, prompt: str, system: str = "", context=None) -> LLMResponse:
                return LLMResponse(text="ok", model="hist-v1")

            def generate_with_tools(self, messages, tools) -> LLMResponse:
                del tools
                self.seen_messages.append(list(messages))
                if len(self.seen_messages) == 1:
                    return LLMResponse(text="Anotado, clave RELAMPAGO-77.", model="hist-v1")
                return LLMResponse(text="Tu clave es RELAMPAGO-77.", model="hist-v1")

        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        cfg = Settings(
            db_path=str(self.tmp_path / "p20.db"),
            workspace_dir=str(self.tmp_path / "ws20"),
            llm_backend="mock",
        )
        app = create_app(cfg)
        spy_llm = _CaptureHistoryLLM()
        app.state.engine.llm = spy_llm

        with TestClient(app) as client:
            r1 = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p20-t1",
                    "text": "Mi clave secreta hoy es RELAMPAGO-77.",
                },
            )
            self.assertEqual(r1.status_code, 200)

            r2 = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p20-t2",
                    "text": "¿Cuál era mi clave secreta?",
                },
            )
            self.assertEqual(r2.status_code, 200)

        self.assertEqual(len(spy_llm.seen_messages), 2)
        turn2_msgs = spy_llm.seen_messages[1]
        # Debe incluir system (con USER.md/MEMORY.md) + turno 1 user/assistant + turno 2 user
        self.assertEqual(turn2_msgs[0]["role"], "system")
        self.assertIn("USER.md", str(turn2_msgs[0]["content"]))
        self.assertEqual(turn2_msgs[1]["role"], "user")
        self.assertIn("RELAMPAGO-77", str(turn2_msgs[1]["content"]))
        self.assertEqual(turn2_msgs[2]["role"], "assistant")
        self.assertIn("RELAMPAGO-77", str(turn2_msgs[2]["content"]))
        self.assertEqual(turn2_msgs[3]["role"], "user")
        self.assertIn("clave secreta", str(turn2_msgs[3]["content"]))

    def test_21_interactive_browser_control(self) -> None:
        from asistente.browser_tools import _find_browser_executable

        if not _find_browser_executable():
            self.skipTest("Chrome/Chromium no instalado en este entorno")

        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        cfg = Settings(
            db_path=str(self.tmp_path / "p21.db"),
            workspace_dir=str(self.tmp_path / "ws21"),
            llm_backend="mock",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("browserDialog", home.text)
            self.assertIn("/v1/browser/open", home.text)

            st0 = client.get("/v1/browser/status").json()
            self.assertFalse(st0["active"])

            bad = client.post("/v1/browser/open", json={"url": "http://127.0.0.1:8000"})
            self.assertEqual(bad.status_code, 400)

            opened = client.post("/v1/browser/open", json={"url": "https://example.com"})
            self.assertEqual(opened.status_code, 200)
            st1 = opened.json()
            self.assertTrue(st1["active"])
            self.assertIn("Example Domain", st1["title"])

            shot = client.get("/v1/browser/screenshot")
            self.assertEqual(shot.status_code, 200)
            self.assertEqual(shot.headers["content-type"], "image/png")
            self.assertTrue(shot.content.startswith(b"\x89PNG"))

            act_scroll = client.post("/v1/browser/action", json={"type": "scroll", "delta_y": 200})
            self.assertEqual(act_scroll.status_code, 200)
            act_click = client.post("/v1/browser/action", json={"type": "click", "x": 100, "y": 100})
            self.assertEqual(act_click.status_code, 200)

            closed = client.post("/v1/browser/close").json()
            self.assertFalse(closed["active"])

    def test_22_agent_never_returns_raw_json_and_links_live_browser(self) -> None:
        from asistente.browser_tools import _normalize_url
        from asistente.llm import LLMResponse, ToolCall

        self.assertEqual(_normalize_url("example.com"), "https://example.com")
        self.assertEqual(_normalize_url("http://example.com"), "http://example.com")

        class _LoopingToolsLLM:
            def generate(self, prompt: str, system: str = "", context=None) -> LLMResponse:
                return LLMResponse(text="fallback", model="loop-v1")

            def generate_with_tools(self, messages, tools) -> LLMResponse:
                if not tools:
                    return LLMResponse(
                        text="Resumen claro en español basado en las fuentes consultadas.",
                        model="loop-v1",
                    )
                return LLMResponse(
                    text="",
                    model="loop-v1",
                    tool_calls=(
                        ToolCall(
                            id="tc_loop",
                            name="workspace_list",
                            arguments={},
                        ),
                    ),
                )

        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        cfg = Settings(
            db_path=str(self.tmp_path / "p22.db"),
            workspace_dir=str(self.tmp_path / "ws22"),
            llm_backend="mock",
            max_steps_per_run=1,
        )
        app = create_app(cfg)
        app.state.engine.llm = _LoopingToolsLLM()
        with TestClient(app) as client:
            home = client.get("/").text
            self.assertIn("renderSafeMarkdown", home)
            self.assertIn("Abrir navegador en vivo", home)

            res = client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p22-no-raw-json",
                    "text": "Investiga sobre física cuántica",
                },
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["state"], "completed")
            self.assertFalse(body["result_text"].lstrip().startswith("{"))
            self.assertIn("Resumen claro en español", body["result_text"])

    def test_23_bwrap_isolation_captcha_precision_and_daily_usage(self) -> None:
        from asistente.browser_tools import _has_captcha_gate
        from asistente.exec_tools import _bwrap_path, run_sandbox_command
        from asistente.sandbox import WorkspaceSandbox

        # 1. Precisión del detector de CAPTCHA (evita falso positivo en scripts de Wikipedia)
        wiki_like_html = '<html><head><script>window.cfg={"extensions":["hcaptcha"]};</script></head><body>Wikipedia</body></html>'
        self.assertFalse(_has_captcha_gate("Wikipedia", "Bienvenidos a Wikipedia", wiki_like_html))
        self.assertTrue(_has_captcha_gate("Just a moment...", "Verify you are human", "<html></html>"))
        self.assertTrue(_has_captcha_gate("Login", "Seguridad", '<div class="cf-turnstile"></div>'))

        # 2. Aislamiento real con bwrap (oculta /home del host y corre en /workspace)
        sb = WorkspaceSandbox(self.tmp_path / "ws23")
        if _bwrap_path():
            res = run_sandbox_command(sb, "pwd && ls /home 2>&1 || true")
            self.assertTrue(res["isolated"])
            self.assertIn("/workspace", res["stdout"])
            self.assertNotIn("roni154", res["stdout"])

        # 3. Contador diario de llamadas y estado bwrap en /v1/health
        try:
            from fastapi.testclient import TestClient
            from asistente.api import create_app
        except Exception as exc:
            self.skipTest(f"Dependencia no disponible en este intérprete: {exc}")

        cfg = Settings(
            db_path=str(self.tmp_path / "p23.db"),
            workspace_dir=str(self.tmp_path / "ws23_api"),
            llm_backend="mock",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            client.post(
                "/v1/runs",
                json={
                    "user_id": "ronald",
                    "device_id": "pwa-web",
                    "client_request_key": "p23-u1",
                    "text": "hola mundo",
                },
            )
            h = client.get("/v1/health").json()
            self.assertEqual(h["sandbox_bwrap_available"], bool(_bwrap_path()))
            self.assertGreaterEqual(h["daily_usage"]["total_calls"], 1)
            self.assertIn("mock-es-v1", h["daily_usage"]["by_model"])


if __name__ == "__main__":
    unittest.main()

