"""Regression checks for optional SMPL parser imports."""

import subprocess
import sys
import textwrap


def test_parser_reports_missing_torch():
    """The direct parser import reports the original missing dependency."""
    code = textwrap.dedent("""
        import importlib
        import importlib.abc
        import sys

        class WithoutTorch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch":
                    raise ModuleNotFoundError("No module named 'torch'", name="torch")

        sys.meta_path.insert(0, WithoutTorch())
        from loco_mujoco import smpl

        assert smpl.SMPLH_BONE_ORDER_NAMES
        try:
            importlib.import_module("loco_mujoco.smpl.parser")
        except ModuleNotFoundError as exc:
            assert exc.name == "torch"
        else:
            raise AssertionError("The parser imported without Torch")
    """)
    subprocess.run([sys.executable, "-c", code], check=True)
