# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/llmp_literals.py, the hard-coded expected-value check, and the check over this tree."""

import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import llmp_literals as literals  # noqa: E402


def problems(text, name="tests/unit/x_test.cc"):
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / name
        path.parent.mkdir(parents=True)
        path.write_text(text)
        return literals.check(pathlib.Path(d), [name])[1]


class Literals(unittest.TestCase):
    def test_significant_digits(self):
        self.assertEqual(literals.significant_digits("0.9869637489318848"), 16)
        self.assertEqual(literals.significant_digits("-30.5178F"), 6)
        self.assertEqual(literals.significant_digits("10.0"), 1)
        self.assertEqual(literals.significant_digits("0.5f"), 1)
        self.assertEqual(literals.significant_digits("1e-5"), 1)
        self.assertEqual(literals.significant_digits("42"), 0)
        self.assertEqual(literals.significant_digits("0x3f800000"), 0)

    def test_reference_values_pasted_into_a_test_are_refused(self):
        values = ", ".join(f"0.{12345 + i}67" for i in range(8))
        found = problems(f"const std::array<double, 8> want = {{{values}}};\n")
        self.assertEqual(len(found), 1)
        self.assertIn("x_test.cc:1:", found[0])
        self.assertIn("8 precise float literals", found[0])

    def test_hand_written_inputs_pass(self):
        text = ("std::vector<float> x = {1.0f, 0.0f, 0.5f, -2.25f, 3.0f, 0.125f, 10.0, 1e-5,\n"
                "  1.0f, 0.0f, 0.5f, -2.25f, 3.0f, 0.125f, 10.0, 1e-5};\n"
                "const float seven[] = {0.1234567f, 0.2345678f, 0.3456789f, 0.4567891f,\n"
                "  0.5678912f, 0.6789123f, 0.7891234f};\n")
        self.assertEqual(problems(text), [])

    def test_float_bits_as_hex_count_and_edge_patterns_pass(self):
        edges = ", ".join(["0x7f800000U", "0xff800000U", "0x80000000U", "0x7fc00001U"] * 4)
        self.assertEqual(problems(f"constexpr std::array<std::uint32_t, 16> b{{{edges}}};\n"), [])
        captured = ", ".join(f"0x{0xc0000000 + i * 977:08x}U" for i in range(24))
        found = problems(f"constexpr std::array<std::uint32_t, 24> b{{{captured}}};\n")
        self.assertEqual(len(found), 1)
        self.assertIn("24 32-bit hex literals", found[0])

    def test_nested_rows_count_as_one_table(self):
        rows = ",\n".join("{" + ", ".join(f"{r}.{1000 + c}1" for c in range(2)) + "}"
                          for r in range(4))
        found = problems(f"constexpr float t[4][2] = {{{rows}}};\n")
        self.assertEqual(len(found), 1)
        self.assertIn("an initializer of 8 literals", found[0])

    def test_comments_strings_and_other_paths_are_ignored(self):
        values = ", ".join(f"0.{12345 + i}67" for i in range(8))
        self.assertEqual(problems(f"// {{{values}}}\nauto s = \"{{{values}}}\";\n"), [])
        self.assertEqual(problems(f"double w[] = {{{values}}};\n", name="src/x/y.cc"), [])

    def test_mixed_initializers_are_not_literal_tables(self):
        values = ", ".join(f"0.{12345 + i}67" for i in range(8))
        self.assertEqual(problems(f"Row r = {{name, {values}}};\n"), [])


class Tree(unittest.TestCase):
    def test_tree_passes_and_every_grandfathered_entry_exists(self):
        checked, found = literals.check(REPO, literals.scope_files(REPO))
        self.assertGreater(checked, 100)
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
