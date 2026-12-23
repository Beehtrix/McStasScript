import json
import os
import os.path
import shutil
import tempfile
import threading
import unittest

from mcstasscript.interface.instr import McStas_instr
from mcstasscript.helper.beam_dump_database import BeamDumpDatabase


class BeamDumpDatabaseTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir, True)

    def _patch_mkdir_race(self, target):
        """
        Holds every os.mkdir call for target at a barrier so two threads
        always try to create the same directory at the same moment, like
        two processes that both ran the existence check before either
        created the directory.
        """
        barrier = threading.Barrier(2)
        real_mkdir = os.mkdir
        target = os.path.abspath(target)

        def racy_mkdir(path, *args, **kwargs):
            if os.path.abspath(os.fspath(path)) == target:
                try:
                    barrier.wait(timeout=5)
                except threading.BrokenBarrierError:
                    pass
            return real_mkdir(path, *args, **kwargs)

        os.mkdir = racy_mkdir
        self.addCleanup(setattr, os, "mkdir", real_mkdir)

    def _run_two_threads(self, func):
        results = []

        def runner():
            try:
                results.append(func())
            except Exception as exc:
                results.append(exc)

        threads = [threading.Thread(target=runner) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return results

    def test_create_new_database_is_idempotent(self):
        db = BeamDumpDatabase("test_instrument", self.temp_dir)
        db.create_new_database(db.database_path)
        self.assertTrue(os.path.isdir(db.database_path))

    def test_concurrent_initialization(self):
        name = "race_instrument"
        db_path = os.path.join(self.temp_dir, name + "_db")
        self._patch_mkdir_race(db_path)
        results = self._run_two_threads(
            lambda: BeamDumpDatabase(name, self.temp_dir))
        self.assertEqual([isinstance(r, Exception) for r in results],
                         [False, False], results)
        self.assertTrue(os.path.isdir(db_path))

    def test_concurrent_instrument_creation(self):
        name = "race_demo"
        db_path = os.path.join(self.temp_dir, name + "_db")
        self._patch_mkdir_race(db_path)
        results = self._run_two_threads(
            lambda: McStas_instr(name, input_path=self.temp_dir))
        self.assertEqual([isinstance(r, Exception) for r in results],
                         [False, False], results)
        self.assertTrue(os.path.isdir(db_path))

    def test_concurrent_dump_point_folder_creation(self):
        db = BeamDumpDatabase("test_instrument", self.temp_dir)
        dump_point_path = os.path.join(db.database_path, "my_component")
        self._patch_mkdir_race(dump_point_path)
        results = self._run_two_threads(
            lambda: db.create_folder_for_dump_point("my_component"))
        self.assertEqual(results, [dump_point_path, dump_point_path])
        self.assertTrue(os.path.isdir(dump_point_path))

    def test_existing_database_is_loaded(self):
        db = BeamDumpDatabase("test_instrument", self.temp_dir)
        point_path = db.create_folder_for_dump_point("my_component")
        dump = {"data_path": "data.mcpl", "parameters": {},
                "dump_point": "my_component", "run_name": "run",
                "time_loaded": "01/01/2026 00:00:00", "comment": "",
                "tag": 0, "record_name": "run_0"}
        with open(os.path.join(point_path, "run_0.json"), "w") as handle:
            json.dump(dump, handle)

        loaded = BeamDumpDatabase("test_instrument", self.temp_dir)
        self.assertIn("my_component", loaded.data)
        self.assertIn("run", loaded.data["my_component"])
        self.assertIn(0, loaded.data["my_component"]["run"])


if __name__ == "__main__":
    unittest.main()
