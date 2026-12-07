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


if __name__ == "__main__":
    unittest.main()

