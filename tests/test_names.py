import unittest

from p3d.assembly.names import part_name, read, relation


class PartNamesTest(unittest.TestCase):
    def test_names_are_read_as_words_in_any_case_and_by_substring_in_cjk(self):
        self.assertEqual(read("L_Arm"), (frozenset({"arm"}), -1))
        self.assertEqual(read("RightShoe02.stl"), (frozenset({"foot"}), 1))
        self.assertEqual(read("SHOES"), (frozenset({"foot"}), 0))
        self.assertEqual(read("Model 右手"), (frozenset({"hand"}), 1))
        self.assertEqual(read("左眼珠"), (frozenset({"eye"}), -1))        # longest term first: one eye, not two
        self.assertEqual(read("ręce_1"), (frozenset({"hand"}), 0))
        self.assertEqual(read("LHand"), (frozenset({"hand"}), -1))      # a side letter before a word
        self.assertEqual(read("RArm_02"), (frozenset({"arm"}), 1))
        self.assertEqual(read("Muñeca izquierda"), (frozenset({"wrist"}), -1))
        self.assertEqual(read("LHAND"), (frozenset({"hand"}), -1))      # all capitals, nothing between
        self.assertEqual(read("rarm"), (frozenset({"arm"}), 1))
        self.assertEqual(read("REAR_Wheel"), (frozenset(), 0))           # a word, not r + ear
        self.assertEqual(read("Lever"), (frozenset(), 0))
        self.assertEqual(read("左腕"), (frozenset({"arm"}), -1))         # Japanese arm
        self.assertEqual(read("右手首"), (frozenset({"wrist"}), 1))      # Japanese wrist, not a hand
        self.assertEqual(read("左护腕"), (frozenset({"wrist"}), -1))     # Chinese wrist guard
        # names that say nothing: digits, file names, tool names, words that only contain a known one
        for name in ("part_31_A", "Object 7.stl_2", "SubTool12", "Armchair", "Lever", "Merged Parts"):
            self.assertEqual(read(name), (frozenset(), 0), name)

    def test_neighbours_and_sides(self):
        self.assertEqual(relation("Left Hand", "L_Arm"), 1)
        self.assertEqual(relation("Hand", "Sword"), 1)
        self.assertEqual(relation("Axe_Top", "Axe_Bot"), 1)              # pieces of one thing meet
        self.assertEqual(relation("Left Hand", "Right Arm"), -1)
        self.assertEqual(relation("L_Boot", "R_Hand"), -1)               # opposite sides whatever they name
        self.assertEqual(relation("Hand", "Boot"), 0)                    # not neighbours: no say either way
        self.assertEqual(relation("Hat", "part_3"), 0)
        self.assertEqual(relation("Left Right Strap", "R_Arm"), 0)       # both sides named: no side


    def test_a_part_is_read_by_its_object_name_or_volumes_that_agree(self):
        self.assertEqual(part_name("Left Arm", ["skin", "eye"]), "Left Arm")
        self.assertEqual(part_name("Object 3", ["Hand"]), "Hand")
        self.assertEqual(part_name("Object 3", ["Hand", "hand_2"]), "Hand")    # colours of one hand
        self.assertEqual(part_name("Object 3", ["Head", "Eye"]), "")           # a head with its eyes says nothing
        self.assertEqual(part_name("Object 3", ["part_1"]), "")


    def test_the_judgment_says_which_tree_names_favour_as_the_choice_weighed_them(self):
        from p3d.assembly.pipeline import _names_say
        self.assertIn("that arrangement", _names_say({"named": 1, "chosen_named": 0}))
        self.assertIn("the chosen one", _names_say({"named": -1, "chosen_named": 1}))
        self.assertEqual(_names_say({"named": 3, "chosen_named": 2}), "")    # both at the cap: weighed alike
        self.assertEqual(_names_say({"named": -4, "chosen_named": -2}), "")


if __name__ == "__main__":
    unittest.main()
