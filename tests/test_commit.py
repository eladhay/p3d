"""Files written beside their target are committed without overwriting one that appeared meanwhile."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from p3d.threemf import assembled_writer
from p3d.threemf.bambu_project import BambuProject
from p3d.threemf.commit import commit_new, temp_beside
from tests.helpers import temp_dir, write_bambu_like_3mf


class CommitTests(unittest.TestCase):
    def test_each_writer_gets_its_own_temp_file(self):
        out = temp_dir(self) / "a.3mf"
        one, two = temp_beside(out, ".tmp"), temp_beside(out, ".tmp")
        self.assertNotEqual(one, two)
        self.assertTrue(one.exists() and two.exists() and one.parent == out.parent)

    def test_a_target_that_appeared_meanwhile_is_kept_and_the_temp_file_removed(self):
        out = temp_dir(self) / "a.3mf"
        tmp = temp_beside(out, ".tmp")
        tmp.write_text("new")
        out.write_text("theirs")
        with self.assertRaises(FileExistsError):
            commit_new(tmp, out)
        self.assertEqual(out.read_text(), "theirs")
        self.assertFalse(tmp.exists())
        # without hard links the target is checked before the rename
        tmp = temp_beside(out, ".tmp")
        with patch.object(os, "link", side_effect=OSError("no hard links")), self.assertRaises(FileExistsError):
            commit_new(tmp, out)
        self.assertFalse(tmp.exists())
        out.unlink()
        tmp = temp_beside(out, ".tmp")
        tmp.write_text("new")
        with patch.object(os, "link", side_effect=OSError("no hard links")):
            commit_new(tmp, out)
        self.assertEqual(out.read_text(), "new")
        self.assertFalse(tmp.exists())

    def test_without_hard_links_a_target_appearing_before_the_claim_is_kept(self):
        out = temp_dir(self) / "a.3mf"
        tmp = temp_beside(out, ".tmp")
        tmp.write_text("new")

        def raced(*a):                                  # another writer lands its file as the link fails
            out.write_text("theirs")
            raise OSError("no hard links")
        with patch.object(os, "link", side_effect=raced), self.assertRaises(FileExistsError):
            commit_new(tmp, out)
        self.assertEqual(out.read_text(), "theirs")
        self.assertFalse(tmp.exists())

    def test_without_hard_links_a_failed_rename_leaves_no_empty_target(self):
        out = temp_dir(self) / "a.3mf"
        tmp = temp_beside(out, ".tmp")
        tmp.write_text("new")
        with patch.object(os, "link", side_effect=OSError("no hard links")), \
                patch.object(os, "replace", side_effect=OSError("rename refused")), self.assertRaises(OSError):
            commit_new(tmp, out)
        self.assertFalse(out.exists() or tmp.exists())

    def test_the_preview_is_not_written_over_one_another_run_wrote_meanwhile(self):
        root = temp_dir(self)
        p = BambuProject(str(write_bambu_like_3mf(root / "src.3mf")))
        out = root / "out.3mf"
        real = assembled_writer._write_archive

        def racing(tmp, *a):
            real(tmp, *a)
            out.write_text("another run")
        with patch.object(assembled_writer, "_write_archive", side_effect=racing), self.assertRaises(FileExistsError):
            assembled_writer.write_assembled(p, {v.object_id: np.eye(4) for v in p.volumes}, str(out))
        self.assertEqual(out.read_text(), "another run")
        self.assertEqual(sorted(x.name for x in root.iterdir()), ["out.3mf", "src.3mf"])


if __name__ == "__main__":
    unittest.main()
