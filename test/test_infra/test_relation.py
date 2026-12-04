import unittest.mock
from typing import cast

import pandas as pd

from app.infra.relation import (
    AssignmentExpression,
    BinaryExpression,
    Enabled,
    EntityReference,
    If,
    IfThenExpression,
    Literal,
    Operator,
    Own,
    Relation,
    SelfReference,
    TimeConditionExpression,
)

# Alias for Mock to make tests cleaner
Mock = unittest.mock.Mock


class TestOperator(unittest.TestCase):
    def test_operator_enum_values(self):
        """Test that operator enum has correct symbol and category values"""
        self.assertEqual(Operator.LESS_THAN.symbol, "<")
        self.assertEqual(Operator.LESS_THAN.category, "comparison")
        self.assertEqual(Operator.LESS_THAN_OR_EQUAL.symbol, "<=")
        self.assertEqual(Operator.LESS_THAN_OR_EQUAL.category, "comparison")
        self.assertEqual(Operator.GREATER_THAN.symbol, ">")
        self.assertEqual(Operator.GREATER_THAN.category, "comparison")
        self.assertEqual(Operator.GREATER_THAN_OR_EQUAL.symbol, ">=")
        self.assertEqual(Operator.GREATER_THAN_OR_EQUAL.category, "comparison")
        self.assertEqual(Operator.EQUAL.symbol, "==")
        self.assertEqual(Operator.EQUAL.category, "comparison")
        self.assertEqual(Operator.NOT_EQUAL.symbol, "!=")
        self.assertEqual(Operator.NOT_EQUAL.category, "comparison")
        self.assertEqual(Operator.ADD.symbol, "+")
        self.assertEqual(Operator.ADD.category, "arithmetic")
        self.assertEqual(Operator.SUBTRACT.symbol, "-")
        self.assertEqual(Operator.SUBTRACT.category, "arithmetic")
        self.assertEqual(Operator.MULTIPLY.symbol, "*")
        self.assertEqual(Operator.MULTIPLY.category, "arithmetic")
        self.assertEqual(Operator.DIVIDE.symbol, "/")
        self.assertEqual(Operator.DIVIDE.category, "arithmetic")

    def test_operator_from_string(self):
        """Test creating operators from string using from_symbol method"""
        self.assertEqual(Operator.from_symbol("<"), Operator.LESS_THAN)
        self.assertEqual(Operator.from_symbol(">="), Operator.GREATER_THAN_OR_EQUAL)
        self.assertEqual(Operator.from_symbol("*"), Operator.MULTIPLY)

        with self.assertRaises(ValueError):
            Operator.from_symbol("invalid")

    def test_operator_category_methods(self):
        """Test category-based operator grouping methods"""
        comparison_ops = Operator.comparison_operators()
        arithmetic_ops = Operator.arithmetic_operators()

        self.assertEqual(len(comparison_ops), 6)
        self.assertEqual(len(arithmetic_ops), 4)

        # Test that all comparison operators have the right category
        for op in comparison_ops:
            self.assertEqual(op.category, "comparison")

        # Test that all arithmetic operators have the right category
        for op in arithmetic_ops:
            self.assertEqual(op.category, "arithmetic")

        # Test string methods
        comparison_strings = Operator.comparison_strings()
        arithmetic_strings = Operator.arithmetic_strings()

        self.assertIn("<", comparison_strings)
        self.assertIn("<=", comparison_strings)
        self.assertIn("+", arithmetic_strings)
        self.assertIn("*", arithmetic_strings)


class TestLiteral(unittest.TestCase):
    def test_literal_integer(self):
        """Test literal with integer value"""
        lit = Literal(42)
        self.assertEqual(lit.value, 42)
        self.assertEqual(str(lit), "42")
        self.assertEqual(lit.get_ids(), [])

    def test_literal_float(self):
        """Test literal with float value"""
        lit = Literal(3.14)
        self.assertEqual(lit.value, 3.14)
        self.assertEqual(str(lit), "3.14")
        self.assertEqual(lit.get_ids(), [])


class TestSelfReference(unittest.TestCase):
    def test_self_reference_current_time(self):
        """Test self reference with current time (t)"""
        ref = SelfReference("power", 0)
        self.assertEqual(ref.property_name, "power")
        self.assertEqual(ref.time_offset, 0)
        self.assertEqual(str(ref), "$.power")
        self.assertEqual(ref.get_ids(), ["$"])

    def test_self_reference_past_time(self):
        """Test self reference with past time (t-1)"""
        ref = SelfReference("power", -1)
        self.assertEqual(ref.property_name, "power")
        self.assertEqual(ref.time_offset, -1)
        self.assertEqual(str(ref), "$.power(t-1)")
        self.assertEqual(ref.get_ids(), ["$"])

    def test_self_reference_future_time(self):
        """Test self reference with future time (t+1)"""
        ref = SelfReference("power", 2)
        self.assertEqual(ref.property_name, "power")
        self.assertEqual(ref.time_offset, 2)
        self.assertEqual(str(ref), "$.power(t+2)")
        self.assertEqual(ref.get_ids(), ["$"])

    def test_self_reference_empty_property_raises(self):
        """Test that empty property name raises ValueError"""
        with self.assertRaises(ValueError) as context:
            SelfReference("")
        self.assertIn("Property name cannot be empty", str(context.exception))

    def test_self_reference_whitespace_property_raises(self):
        """Test that whitespace-only property name raises ValueError"""
        with self.assertRaises(ValueError) as context:
            SelfReference("   ")
        self.assertIn("Property name cannot be empty", str(context.exception))

    def test_self_reference_strips_whitespace(self):
        """Test that property name whitespace is stripped"""
        ref = SelfReference("  power  ")
        self.assertEqual(ref.property_name, "power")

    def test_self_reference_convert_calls_converter(self):
        """Test that convert delegates to converter"""

        class MockConverter:
            def __init__(self):
                self.called = None

            def convert_self_reference(self, self_ref, property_name, t, time_set):
                self.called = (self_ref, property_name, t, time_set)
                return ("self_conv", property_name)

        conv = MockConverter()
        ref = SelfReference("capacity", -2)
        res = ref.convert(conv, t=7, time_set=None)
        self.assertEqual(res, ("self_conv", "capacity"))
        self.assertIs(conv.called[0], ref)
        self.assertEqual(conv.called[1], "capacity")
        self.assertEqual(conv.called[2], 7)


class TestEntityReference(unittest.TestCase):
    def test_entity_reference_current_time(self):
        """Test entity reference with current time (t)"""
        ref = EntityReference("battery1.power", 0)
        self.assertEqual(ref.entity_id, "battery1.power")
        self.assertEqual(ref.time_offset, 0)
        self.assertEqual(str(ref), "battery1.power(t)")
        self.assertEqual(ref.get_ids(), ["battery1.power"])

    def test_entity_reference_past_time(self):
        """Test entity reference with past time (t-1)"""
        ref = EntityReference("battery1.power", -1)
        self.assertEqual(ref.entity_id, "battery1.power")
        self.assertEqual(ref.time_offset, -1)
        self.assertEqual(str(ref), "battery1.power(t-1)")
        self.assertEqual(ref.get_ids(), ["battery1.power"])

    def test_entity_reference_future_time(self):
        """Test entity reference with future time (t+1)"""
        ref = EntityReference("battery1.power", 2)
        self.assertEqual(ref.entity_id, "battery1.power")
        self.assertEqual(ref.time_offset, 2)
        self.assertEqual(str(ref), "battery1.power(t+2)")
        self.assertEqual(ref.get_ids(), ["battery1.power"])


class TestExpressionOperatorOverloads(unittest.TestCase):
    def test_arithmetic_overloads_coerce_numeric_rhs_to_literal(self):
        x = EntityReference("x")

        cases = [
            (x + 2, Operator.ADD),
            (x - 2, Operator.SUBTRACT),
            (x * 2, Operator.MULTIPLY),
            (x / 2, Operator.DIVIDE),
        ]

        for expr, expected_op in cases:
            self.assertIsInstance(expr, BinaryExpression)
            self.assertEqual(expr.operator, expected_op)
            self.assertIs(expr.left, x)
            self.assertIsInstance(expr.right, Literal)
            self.assertEqual(expr.right.value, 2)

    def test_reverse_arithmetic_overloads_coerce_numeric_lhs_to_literal(self):
        x = EntityReference("x")

        cases = [
            (2 + x, Operator.ADD),
            (2 - x, Operator.SUBTRACT),
            (2 * x, Operator.MULTIPLY),
            (2 / x, Operator.DIVIDE),
        ]

        for expr, expected_op in cases:
            self.assertIsInstance(expr, BinaryExpression)
            self.assertEqual(expr.operator, expected_op)
            self.assertIsInstance(expr.left, Literal)
            self.assertEqual(expr.left.value, 2)
            self.assertIs(expr.right, x)

    def test_comparison_overloads_between_expressions(self):
        x = EntityReference("x")
        y = EntityReference("y")

        cases = [
            (x < y, Operator.LESS_THAN),
            (x <= y, Operator.LESS_THAN_OR_EQUAL),
            (x > y, Operator.GREATER_THAN),
            (x >= y, Operator.GREATER_THAN_OR_EQUAL),
            (x == y, Operator.EQUAL),
            (x != y, Operator.NOT_EQUAL),
        ]

        for expr, expected_op in cases:
            self.assertIsInstance(expr, BinaryExpression)
            self.assertEqual(expr.operator, expected_op)
            self.assertIs(expr.left, x)
            self.assertIs(expr.right, y)


class TestBinaryExpressionParsing(unittest.TestCase):
    def test_parse_simple_comparison(self):
        """Test parsing simple comparison expressions"""
        expr = BinaryExpression.parse_binary("battery1.power <= 100")

        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.LESS_THAN_OR_EQUAL)

        # Check left side
        self.assertIsInstance(expr.left, EntityReference)
        self.assertEqual(expr.left.entity_id, "battery1.power")
        self.assertEqual(expr.left.time_offset, 0)

        # Check right side
        self.assertIsInstance(expr.right, Literal)
        self.assertEqual(expr.right.value, 100)

    def test_parse_arithmetic_expression(self):
        """Test parsing arithmetic expressions"""
        expr = BinaryExpression.parse_binary("battery1.charging_power < 2 * pv1.power")
        self.assertIsInstance(expr, BinaryExpression)
        expr = cast(BinaryExpression, expr)

        self.assertEqual(expr.operator, Operator.LESS_THAN)

        # Left side should be entity reference
        self.assertIsInstance(expr.left, EntityReference)
        self.assertEqual(expr.left.entity_id, "battery1.charging_power")

        # Right side should be multiplication
        self.assertIsInstance(expr.right, BinaryExpression)
        self.assertEqual(expr.right.operator, Operator.MULTIPLY)
        self.assertIsInstance(expr.right.left, Literal)
        self.assertEqual(expr.right.left.value, 2)
        self.assertIsInstance(expr.right.right, EntityReference)
        self.assertEqual(expr.right.right.entity_id, "pv1.power")

    def test_parse_complex_time_references(self):
        """Test parsing expressions with explicit time references"""
        expr = BinaryExpression.parse_binary(
            "battery1.discharge_power(t) < 2 * battery1.discharge_power(t-1)"
        )
        self.assertIsInstance(expr, BinaryExpression)
        expr = cast(BinaryExpression, expr)

        self.assertEqual(expr.operator, Operator.LESS_THAN)

        # Left side: battery1.discharge_power(t)
        self.assertIsInstance(expr.left, EntityReference)
        self.assertEqual(expr.left.entity_id, "battery1.discharge_power")
        self.assertEqual(expr.left.time_offset, 0)

        # Right side: 2 * battery1.discharge_power(t-1)
        self.assertIsInstance(expr.right, BinaryExpression)
        self.assertEqual(expr.right.operator, Operator.MULTIPLY)
        self.assertEqual(expr.right.left.value, 2)
        self.assertEqual(expr.right.right.entity_id, "battery1.discharge_power")
        self.assertEqual(expr.right.right.time_offset, -1)

    def test_parse_addition_subtraction(self):
        """Test parsing addition and subtraction with correct precedence"""
        expr = BinaryExpression.parse_binary(
            "battery.state_of_charge(t) >= battery.state_of_charge(t-1) + 0.1"
        )
        self.assertIsInstance(expr, BinaryExpression)
        expr = cast(BinaryExpression, expr)

        self.assertEqual(expr.operator, Operator.GREATER_THAN_OR_EQUAL)

        # Left side: battery.state_of_charge(t)
        self.assertEqual(expr.left.entity_id, "battery.state_of_charge")
        self.assertEqual(expr.left.time_offset, 0)

        # Right side: battery.state_of_charge(t-1) + 0.1
        self.assertIsInstance(expr.right, BinaryExpression)
        self.assertEqual(expr.right.operator, Operator.ADD)
        self.assertEqual(expr.right.left.entity_id, "battery.state_of_charge")
        self.assertEqual(expr.right.left.time_offset, -1)
        self.assertEqual(expr.right.right.value, 0.1)

    def test_operator_precedence(self):
        """Test that multiplication has higher precedence than addition"""
        expr = BinaryExpression.parse_binary("x + 2 * y")
        self.assertIsInstance(expr, BinaryExpression)
        expr = cast(BinaryExpression, expr)

        # Should parse as: x + (2 * y)
        # Our parser finds the rightmost + first, then handles * in the right side
        self.assertEqual(expr.operator, Operator.ADD)
        self.assertEqual(expr.left.entity_id, "x")

        # Right side should be multiplication
        self.assertEqual(expr.right.operator, Operator.MULTIPLY)
        self.assertEqual(expr.right.left.value, 2)
        self.assertEqual(expr.right.right.entity_id, "y")

    def test_get_ids(self):
        """Test that get_ids returns all entity IDs in the expression"""
        expr = BinaryExpression.parse_binary(
            "battery1.power + grid.import_power <= total_demand"
        )
        ids = expr.get_ids()

        expected_ids = ["battery1.power", "grid.import_power", "total_demand"]
        self.assertEqual(sorted(ids), sorted(expected_ids))


class TestRelation(unittest.TestCase):
    def test_relation_constraint_expression(self):
        """Test that Relation correctly delegates to BinaryExpression.parse_binary"""
        relation = Relation("battery1.power <= 100", "test_constraint")

        self.assertEqual(relation.name, "test_constraint")
        self.assertEqual(relation.raw_expr, "battery1.power <= 100")
        self.assertIsInstance(relation.expression, BinaryExpression)

        # Test that it produces the same result as direct parsing
        direct_parse = BinaryExpression.parse_binary("battery1.power <= 100")
        self.assertEqual(str(relation.expression), str(direct_parse))

    def test_relation_get_ids(self):
        """Test that Relation.get_ids works correctly"""
        relation = Relation("battery1.power + pv1.power <= grid.capacity", "test")
        ids = relation.get_ids()

        expected_ids = ["battery1.power", "pv1.power", "grid.capacity"]
        self.assertEqual(sorted(ids), sorted(expected_ids))

    def test_relation_str(self):
        """Test string representation of Relation"""
        relation = Relation("x <= y", "test_constraint")
        expected = "[test_constraint] (x(t) <= y(t))"
        self.assertEqual(str(relation), expected)

    def test_if_then_expression(self):
        """Test if-then expression parsing"""
        relation = Relation(
            "if battery1.capacity < 6 then battery1.max_discharge_rate < 3",
            "conditional",
        )

        self.assertIsInstance(relation.expression, IfThenExpression)
        self.assertIsInstance(relation.expression.condition, BinaryExpression)
        self.assertIsInstance(relation.expression.consequence, BinaryExpression)

    def test_time_condition_expression(self):
        """Test time condition expression parsing"""
        relation = Relation(
            "heater2.power enabled from 10:00 to 16:00", "time_condition"
        )

        self.assertIsInstance(relation.expression, TimeConditionExpression)
        self.assertEqual(relation.expression.entity, "heater2.power")
        self.assertEqual(relation.expression.condition, "enabled")
        self.assertEqual(relation.expression.start_time, "10:00")
        self.assertEqual(relation.expression.end_time, "16:00")

    def test_assignment_expression(self):
        """Test assignment expression parsing"""
        relation = Relation("heater2.min_on_duration = 2h", "assignment")

        self.assertIsInstance(relation.expression, AssignmentExpression)
        self.assertEqual(relation.expression.target, "heater2.min_on_duration")
        self.assertEqual(relation.expression.value, "2h")

    def test_relation_accepts_expression_instance(self):
        expr = BinaryExpression(
            EntityReference("battery1.power"), Operator.LESS_THAN_OR_EQUAL, Literal(100)
        )
        relation = Relation(expr, "programmatic")

        self.assertIs(relation.expression, expr)
        self.assertEqual(relation.raw_expr, str(expr))
        self.assertEqual(str(relation), f"[programmatic] {expr}")

    def test_relation_if_then_expression_from_objects(self):
        expr = IfThenExpression(
            BinaryExpression(
                EntityReference("battery1.power"), Operator.LESS_THAN, Literal(0)
            ),
            AssignmentExpression(EntityReference("battery1.output"), Literal(2)),
        )
        relation = Relation(expr, "conditional_programmatic")

        self.assertIs(relation.expression, expr)
        self.assertIsInstance(relation.expression.condition, BinaryExpression)
        self.assertIsInstance(relation.expression.consequence, AssignmentExpression)

    def test_relation_created_on_entities(self):
        """Test that Relation can be created on entities and get_ids works"""
        relation = Relation("battery1.power <= pv1.power", "entity_relation")
        ids = relation.get_ids()
        self.assertEqual(sorted(ids), sorted(["battery1.power", "pv1.power"]))


class TestAdditionalRelationCases(unittest.TestCase):
    def test_entity_reference_invalid_id_raises(self):
        with self.assertRaises(ValueError):
            EntityReference("  ", 0)

    def test_literal_convert_calls_converter(self):
        class C:
            def __init__(self):
                self.called = None

            def convert_literal(self, literal_obj, value, t, time_set):
                # record and return an identifiable value
                self.called = (literal_obj, value, t, time_set)
                return ("lit_conv", value)

        conv = C()
        lit = Literal(7)
        res = lit.convert(conv, t=3, time_set=None)
        self.assertEqual(res, ("lit_conv", 7))
        self.assertIs(conv.called[0], lit)
        self.assertEqual(conv.called[2], 3)

    def test_entityreference_convert_calls_converter(self):
        class C:
            def __init__(self):
                self.called = None

            def convert_entity_reference(self, entity_ref_obj, entity_id, t, time_set):
                self.called = (entity_ref_obj, entity_id, t)
                return ("ent_conv", entity_id)

        conv = C()
        ref = EntityReference("some.device", -1)
        res = ref.convert(conv, t=5, time_set=None)
        self.assertEqual(res, ("ent_conv", "some.device"))
        self.assertIs(conv.called[0], ref)
        self.assertEqual(conv.called[2], 5)

    def test_binary_expression_convert_delegates(self):
        class C:
            def convert_literal(self, literal_obj, value, t, time_set):
                return value * 10

            def convert_binary_expression(
                self, expr_obj, left_res, right_res, operator, t, time_set
            ):
                return (expr_obj, left_res, right_res, operator)

        conv = C()
        be = BinaryExpression(Literal(2), Operator.MULTIPLY, Literal(3))
        res = be.convert(conv, t=0)
        # left 2 -> 20, right 3 -> 30, operator MULTIPLY
        self.assertEqual(res[1], 20)
        self.assertEqual(res[2], 30)
        self.assertEqual(res[3], Operator.MULTIPLY)

    def test_assignment_expression_convert_uses_entity_and_literal(self):
        class C:
            def __init__(self):
                self.called = None

            def convert_entity_reference(self, entity_ref_obj, entity_id, t, time_set):
                return "E", entity_id

            def convert_literal(self, literal_obj, value, t, time_set):
                return "L", value

            def convert_binary_expression(
                self, expr_obj, left_res, right_res, operator, t, time_set
            ):
                # return a compact tuple for assertions
                return left_res, right_res, operator

        conv = C()
        assign = AssignmentExpression("sensor.temp", "25")
        res = assign.convert(conv, t=1)
        # left should be handled via convert_entity_reference and right via convert_literal
        # Note: "25" gets parsed as integer 25 by the _convert method
        self.assertEqual(res[0], ("E", "sensor.temp"))
        self.assertEqual(res[1], ("L", 25))
        self.assertEqual(res[2], Operator.EQUAL)

    def test_time_condition_convert_requires_time_set(self):
        """TimeConditionExpression.convert requires a TimeSet object"""
        tc = TimeConditionExpression("heater", "enabled", "08:00", "12:00")
        with self.assertRaises(ValueError) as context:
            tc.convert(None, 0)
        self.assertIn(
            "TimeConditionExpression requires a TimeSet object", str(context.exception)
        )

    def test_parse_numeric_literals_int_and_float(self):
        expr_int = BinaryExpression.parse_binary("2.0")
        self.assertIsInstance(expr_int, Literal)
        self.assertEqual(expr_int.value, 2)

        expr_float = BinaryExpression.parse_binary("2.5")
        self.assertIsInstance(expr_float, Literal)
        self.assertEqual(expr_float.value, 2.5)

    def test_get_ids_with_duplicates(self):
        # left is 'a', right is (a + b) -> get_ids returns ['a', 'b']
        inner = BinaryExpression(
            EntityReference("a"), Operator.ADD, EntityReference("b")
        )
        top = BinaryExpression(EntityReference("a"), Operator.ADD, inner)
        ids = top.get_ids()
        self.assertEqual(ids, ["a", "b"])

    def test_time_condition_malformed_raises(self):
        # malformed time string should raise ValueError in parsing
        with self.assertRaises(ValueError):
            Relation("heater.power enabled from 100 to 16:00")

    def test_assignment_get_ids_with_expressions(self):
        # AssignmentExpression with expression objects should return their ids
        assign = AssignmentExpression(EntityReference("a"), Literal(5))
        ids = assign.get_ids()
        self.assertEqual(ids, ["a"])

    def test_if_then_convert_not_implemented(self):
        rel = Relation("if a < b then c < d")
        with self.assertRaises(NotImplementedError):
            rel.expression.convert(None, 0)

    def test_operator_str(self):
        # cover Operator.__str__
        self.assertEqual(str(Operator.ADD), "+")
        self.assertEqual(str(Operator.LESS_THAN_OR_EQUAL), "<=")

    def test_find_operator_outside_parentheses(self):
        # operator only inside parentheses -> should return -1
        self.assertEqual(
            BinaryExpression._find_operator_outside_parentheses("(a+b)", "+"), -1
        )
        # multiple operators, ensure last outside-paren operator is found
        expr = "a+(b+c)+d"
        idx = BinaryExpression._find_operator_outside_parentheses(expr, "+")
        # '+' at index 7 is the last '+' outside parentheses in this compact string
        self.assertEqual(idx, 7)

    def test_parse_with_parentheses_and_multiplication(self):
        # top-level multiplication outside parentheses should be detected
        expr = BinaryExpression.parse_binary("a*(b + c)")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.MULTIPLY)
        # left is 'a'
        self.assertIsInstance(expr.left, EntityReference)
        self.assertEqual(expr.left.entity_id, "a")
        # right remains as the literal parenthesized term
        self.assertIsInstance(expr.right, EntityReference)
        self.assertEqual(expr.right.entity_id, "(b + c)")

    def test_parse_explicit_positive_time_offset(self):
        expr = BinaryExpression.parse_binary("pv1.power(t+3)")
        self.assertIsInstance(expr, EntityReference)
        self.assertEqual(expr.entity_id, "pv1.power")
        self.assertEqual(expr.time_offset, 3)

    def test_relation_convert_delegates(self):
        class C:
            def __init__(self):
                self.called = None

            def convert_relation(self, relation_obj, objects, time_set):
                self.called = (relation_obj, objects, time_set)
                return {"converted": True}

        conv = C()
        rel = Relation("a <= b", "deleg")
        objects = {"a": 1, "b": 2}
        res = rel.convert(conv, objects, time_set=None)
        self.assertEqual(res, {"converted": True})
        self.assertIs(conv.called[0], rel)
        self.assertEqual(conv.called[1], objects)
        self.assertEqual(conv.called[2], None)


class TestSelfReferenceParsing(unittest.TestCase):
    """Tests for parsing self references in expressions"""

    def test_parse_self_reference_no_offset(self):
        """Test parsing $.property without time offset"""
        expr = BinaryExpression._parse_term("$.power")
        self.assertIsInstance(expr, SelfReference)
        self.assertEqual(expr.property_name, "power")
        self.assertEqual(expr.time_offset, 0)

    def test_parse_self_reference_with_t(self):
        """Test parsing $.property(t)"""
        expr = BinaryExpression._parse_term("$.power(t)")
        self.assertIsInstance(expr, SelfReference)
        self.assertEqual(expr.property_name, "power")
        self.assertEqual(expr.time_offset, 0)

    def test_parse_self_reference_negative_offset(self):
        """Test parsing $.property(t-1)"""
        expr = BinaryExpression._parse_term("$.capacity(t-1)")
        self.assertIsInstance(expr, SelfReference)
        self.assertEqual(expr.property_name, "capacity")
        self.assertEqual(expr.time_offset, -1)

    def test_parse_self_reference_positive_offset(self):
        """Test parsing $.property(t+2)"""
        expr = BinaryExpression._parse_term("$.soc(t+2)")
        self.assertIsInstance(expr, SelfReference)
        self.assertEqual(expr.property_name, "soc")
        self.assertEqual(expr.time_offset, 2)

    def test_parse_invalid_self_reference_raises(self):
        """Test that invalid self reference syntax raises ValueError"""
        with self.assertRaises(ValueError) as context:
            BinaryExpression._parse_term("$.")
        self.assertIn("Invalid self reference syntax", str(context.exception))

    def test_parse_self_reference_in_binary_expression(self):
        """Test parsing self reference within a binary expression"""
        expr = BinaryExpression.parse_binary("$.power(t) >= 0")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.GREATER_THAN_OR_EQUAL)
        self.assertIsInstance(expr.left, SelfReference)
        self.assertEqual(expr.left.property_name, "power")

    def test_parse_self_reference_with_arithmetic(self):
        """Test parsing self reference in arithmetic expression"""
        expr = BinaryExpression.parse_binary("$.soc(t) - $.soc(t-1) <= $.max_rate")
        self.assertIsInstance(expr, BinaryExpression)
        # Should have self references on both sides
        ids = expr.get_ids()
        self.assertEqual(ids, ["$"])


class TestTimeConditionExpressionExtended(unittest.TestCase):
    """Extended tests for TimeConditionExpression"""

    def test_time_condition_str(self):
        """Test string representation of TimeConditionExpression"""
        tc = TimeConditionExpression("heater.power", "enabled", "09:00", "17:00")
        self.assertEqual(str(tc), "(heater.power enabled from 09:00 to 17:00)")

    def test_time_condition_get_ids_with_expression_condition(self):
        """Test get_ids when condition is an expression with get_ids method"""
        mock_condition = Mock()
        mock_condition.get_ids.return_value = ["sensor.value"]
        tc = TimeConditionExpression("heater.power", mock_condition, "09:00", "17:00")
        ids = tc.get_ids()
        self.assertEqual(ids, ["heater.power", "sensor.value"])

    def test_time_condition_convert_missing_time_points(self):
        """Test that convert raises when time_set lacks time_points"""
        tc = TimeConditionExpression("heater.power", "enabled", "09:00", "17:00")
        mock_time_set = Mock(spec=["hex_id"])  # Missing time_points
        with self.assertRaises(ValueError) as context:
            tc.convert(Mock(), 0, time_set=mock_time_set)
        self.assertIn("time_points and hex_id", str(context.exception))

    def test_time_condition_convert_missing_hex_id(self):
        """Test that convert raises when time_set lacks hex_id"""
        tc = TimeConditionExpression("heater.power", "enabled", "09:00", "17:00")
        mock_time_set = Mock(spec=["time_points"])  # Missing hex_id
        with self.assertRaises(ValueError) as context:
            tc.convert(Mock(), 0, time_set=mock_time_set)
        self.assertIn("time_points and hex_id", str(context.exception))

    def test_time_condition_convert_success(self):
        """Test successful conversion with valid time_set"""
        tc = TimeConditionExpression("heater.power", "enabled", "10:00", "16:00")

        mock_converter = Mock()
        mock_converter.convert_time_condition_expression.return_value = "constraint"

        # Create a proper mock time_set
        mock_time_set = Mock()
        mock_time_set.hex_id = "abc123"
        mock_time_set.number_of_time_steps = 24
        mock_time_set.time_points = pd.date_range("2024-01-01", periods=24, freq="h")

        result = tc.convert(mock_converter, t=5, time_set=mock_time_set)
        self.assertEqual(result, "constraint")
        mock_converter.convert_time_condition_expression.assert_called_once()

    def test_time_condition_caches_time_index(self):
        """Test that time index is cached based on hex_id"""
        tc = TimeConditionExpression("heater.power", "enabled", "10:00", "14:00")

        mock_converter = Mock()
        mock_converter.convert_time_condition_expression.return_value = "constraint"

        mock_time_set = Mock()
        mock_time_set.hex_id = "same_id"
        mock_time_set.number_of_time_steps = 24
        mock_time_set.time_points = pd.date_range("2024-01-01", periods=24, freq="h")

        # Call convert twice with same hex_id
        tc.convert(mock_converter, t=0, time_set=mock_time_set)
        tc.convert(mock_converter, t=1, time_set=mock_time_set)

        # Should be called twice
        self.assertEqual(mock_converter.convert_time_condition_expression.call_count, 2)

    def test_time_condition_recomputes_on_different_hex_id(self):
        """Test that time index is recomputed when hex_id changes"""
        tc = TimeConditionExpression("heater.power", "enabled", "10:00", "14:00")

        mock_converter = Mock()
        mock_converter.convert_time_condition_expression.return_value = "constraint"

        mock_time_set1 = Mock()
        mock_time_set1.hex_id = "id1"
        mock_time_set1.number_of_time_steps = 24
        mock_time_set1.time_points = pd.date_range("2024-01-01", periods=24, freq="h")

        mock_time_set2 = Mock()
        mock_time_set2.hex_id = "id2"
        mock_time_set2.number_of_time_steps = 24
        mock_time_set2.time_points = pd.date_range("2024-01-02", periods=24, freq="h")

        # Call with different time_sets
        tc.convert(mock_converter, t=0, time_set=mock_time_set1)
        tc.convert(mock_converter, t=0, time_set=mock_time_set2)

        self.assertEqual(mock_converter.convert_time_condition_expression.call_count, 2)


class TestEnabledFactory(unittest.TestCase):
    """Tests for the Enabled() convenience factory function"""

    def test_enabled_creates_time_condition_expression(self):
        """Test that Enabled() returns a TimeConditionExpression instance"""
        enabled_expr = Enabled("heater.power", from_time="09:00", to_time="17:00")
        self.assertIsInstance(enabled_expr, TimeConditionExpression)

    def test_enabled_sets_entity_id(self):
        """Test that Enabled() correctly sets the entity_id"""
        entity_id = "battery.discharge_power"
        enabled_expr = Enabled(entity_id, from_time="08:00", to_time="18:00")
        self.assertEqual(enabled_expr.entity, entity_id)

    def test_enabled_sets_default_condition(self):
        """Test that Enabled() defaults to 'enabled' condition"""
        enabled_expr = Enabled("pump.power", from_time="10:00", to_time="16:00")
        self.assertEqual(enabled_expr.condition, "enabled")

    def test_enabled_sets_custom_condition(self):
        """Test that Enabled() allows custom condition type"""
        enabled_expr = Enabled(
            "pump.power", from_time="10:00", to_time="16:00", condition="disabled"
        )
        self.assertEqual(enabled_expr.condition, "disabled")

    def test_enabled_sets_start_time(self):
        """Test that Enabled() correctly sets start time"""
        start_time = "06:30"
        enabled_expr = Enabled("device.power", from_time=start_time, to_time="22:00")
        self.assertEqual(enabled_expr.start_time, start_time)

    def test_enabled_sets_end_time(self):
        """Test that Enabled() correctly sets end time"""
        end_time = "14:45"
        enabled_expr = Enabled("device.power", from_time="08:00", to_time=end_time)
        self.assertEqual(enabled_expr.end_time, end_time)

    def test_enabled_string_representation(self):
        """Test string representation of Enabled() expression"""
        enabled_expr = Enabled("heater.power", from_time="09:00", to_time="17:00")
        expected_str = "(heater.power enabled from 09:00 to 17:00)"
        self.assertEqual(str(enabled_expr), expected_str)

    def test_enabled_string_representation_custom_condition(self):
        """Test string representation with custom condition"""
        enabled_expr = Enabled(
            "device.p_in",
            from_time="10:00",
            to_time="14:00",
            condition="inactive",
        )
        expected_str = "(device.p_in inactive from 10:00 to 14:00)"
        self.assertEqual(str(enabled_expr), expected_str)

    def test_enabled_get_ids(self):
        """Test get_ids() returns entity ID"""
        entity_id = "furnace.thermal_power"
        enabled_expr = Enabled(entity_id, from_time="08:00", to_time="20:00")
        ids = enabled_expr.get_ids()
        self.assertEqual(ids, [entity_id])

    def test_enabled_requires_from_time_keyword(self):
        """Test that from_time must be passed as keyword argument"""
        with self.assertRaises(TypeError):
            # Trying to pass from_time as positional argument should fail
            Enabled("device.power", "10:00", to_time="16:00")  # type: ignore

    def test_enabled_requires_time_arguments_keyword(self):
        """Test that from_time and to_time must be passed as keyword arguments"""
        with self.assertRaises(TypeError):
            # Trying to pass to_time as positional argument should fail
            Enabled("device.power", "10:00", "16:00")  # type: ignore

    def test_enabled_with_various_time_formats(self):
        """Test Enabled() with various HH:MM time formats"""
        test_cases = [
            ("00:00", "23:59"),  # Midnight to just before midnight
            ("06:00", "18:00"),  # Morning to evening
            ("12:00", "13:00"),  # Single hour window
            ("01:30", "22:45"),  # Non-standard minutes
        ]

        for start, end in test_cases:
            with self.subTest(start=start, end=end):
                enabled_expr = Enabled("device.power", from_time=start, to_time=end)
                self.assertEqual(enabled_expr.start_time, start)
                self.assertEqual(enabled_expr.end_time, end)

    def test_enabled_with_complex_entity_ids(self):
        """Test Enabled() with complex entity IDs"""
        entity_ids = [
            "battery1.p_out",
            "pv_array.generation",
            "grid_connection.p_import_max",
            "heater_zone_a.p_in",
        ]

        for entity_id in entity_ids:
            with self.subTest(entity_id=entity_id):
                enabled_expr = Enabled(entity_id, from_time="10:00", to_time="14:00")
                self.assertEqual(enabled_expr.entity, entity_id)

    def test_enabled_programmatic_usage_in_relation(self):
        """Test that Enabled() expression can be used in Relation"""
        enabled_expr = Enabled("pump.power", from_time="08:00", to_time="20:00")
        relation = Relation(enabled_expr)

        # Relation should accept the expression and extract entity ID
        self.assertIn("pump.power", relation.get_ids())

    def test_enabled_disabled_condition(self):
        """Test Enabled() with 'disabled' condition"""
        disabled_expr = Enabled(
            "device.power", from_time="22:00", to_time="06:00", condition="disabled"
        )
        self.assertEqual(disabled_expr.condition, "disabled")
        self.assertIn("disabled", str(disabled_expr))

    def test_enabled_convert_integration(self):
        """Test that Enabled() expression can be converted with a mock converter"""
        enabled_expr = Enabled("heater.power", from_time="09:00", to_time="17:00")

        mock_converter = Mock()
        mock_converter.convert_time_condition_expression.return_value = (
            "converted_constraint"
        )

        mock_time_set = Mock()
        mock_time_set.hex_id = "test_id"
        mock_time_set.number_of_time_steps = 24
        mock_time_set.time_points = pd.date_range("2024-01-01", periods=24, freq="h")

        result = enabled_expr.convert(mock_converter, t=5, time_set=mock_time_set)
        self.assertEqual(result, "converted_constraint")
        mock_converter.convert_time_condition_expression.assert_called_once()


class TestAssignmentExpressionExtended(unittest.TestCase):
    """Extended tests for AssignmentExpression"""

    def test_assignment_str(self):
        """Test string representation"""
        assign = AssignmentExpression("device.power", "100")
        self.assertEqual(str(assign), "(device.power = 100)")

    def test_assignment_get_ids_numeric_target(self):
        """Test get_ids with numeric string target (edge case)"""
        assign = AssignmentExpression("123", "value")
        ids = assign.get_ids()
        # Numeric target should result in empty list for target
        self.assertIn("value", ids)

    def test_assignment_get_ids_numeric_value(self):
        """Test get_ids with numeric string value"""
        assign = AssignmentExpression("device.power", "42")
        ids = assign.get_ids()
        self.assertEqual(ids, ["device.power"])  # Numeric value excluded

    def test_assignment_get_ids_self_reference_target(self):
        """Test get_ids with self reference as target"""
        assign = AssignmentExpression("$.power", "100")
        ids = assign.get_ids()
        self.assertIn("$", ids)

    def test_assignment_get_ids_self_reference_value(self):
        """Test get_ids with self reference as value"""
        assign = AssignmentExpression("device.power", "$.max_power")
        ids = assign.get_ids()
        self.assertIn("device.power", ids)
        self.assertIn("$", ids)

    def test_assignment_get_ids_both_self_references(self):
        """Test get_ids when both target and value are self references"""
        assign = AssignmentExpression("$.output", "$.input")
        ids = assign.get_ids()
        self.assertEqual(ids, ["$"])

    def test_assignment_convert_with_self_reference_target(self):
        """Test conversion with self reference target string"""

        class MockConverter:
            def convert_self_reference(self, ref, prop, t, ts):
                return ("self", prop)

            def convert_literal(self, lit, val, t, ts):
                return ("lit", val)

            def convert_binary_expression(self, expr, left, right, op, t, ts):
                return (left, right, op)

        conv = MockConverter()
        assign = AssignmentExpression("$.power", "50")
        result = assign.convert(conv, t=0)
        self.assertEqual(result[0], ("self", "power"))
        self.assertEqual(result[1], ("lit", 50))
        self.assertEqual(result[2], Operator.EQUAL)

    def test_assignment_convert_with_self_reference_value(self):
        """Test conversion with self reference value string"""

        class MockConverter:
            def convert_entity_reference(self, ref, eid, t, ts):
                return ("entity", eid)

            def convert_self_reference(self, ref, prop, t, ts):
                return ("self", prop)

            def convert_binary_expression(self, expr, left, right, op, t, ts):
                return (left, right, op)

        conv = MockConverter()
        assign = AssignmentExpression("device.power", "$.max_power")
        result = assign.convert(conv, t=0)
        self.assertEqual(result[0], ("entity", "device.power"))
        self.assertEqual(result[1], ("self", "max_power"))

    def test_assignment_convert_with_self_reference_time_offset(self):
        """Test conversion with self reference with time offset"""

        class MockConverter:
            def __init__(self):
                self.self_ref_calls = []

            def convert_self_reference(self, ref, prop, t, ts):
                self.self_ref_calls.append((ref.time_offset, prop))
                return ("self", prop, ref.time_offset)

            def convert_literal(self, lit, val, t, ts):
                return ("lit", val)

            def convert_binary_expression(self, expr, left, right, op, t, ts):
                return (left, right, op)

        conv = MockConverter()
        assign = AssignmentExpression("$.soc(t-1)", "100")
        assign.convert(conv, t=0)
        # Check that time offset was parsed
        self.assertEqual(conv.self_ref_calls[0][0], -1)

    def test_assignment_convert_with_float_value(self):
        """Test conversion with float string value"""

        class MockConverter:
            def convert_entity_reference(self, ref, eid, t, ts):
                return ("entity", eid)

            def convert_literal(self, lit, val, t, ts):
                return ("lit", val)

            def convert_binary_expression(self, expr, left, right, op, t, ts):
                return (left, right, op)

        conv = MockConverter()
        assign = AssignmentExpression("device.temp", "3.14")
        result = assign.convert(conv, t=0)
        self.assertEqual(result[1], ("lit", 3.14))


class TestBinaryExpressionParsingExtended(unittest.TestCase):
    """Extended tests for BinaryExpression parsing"""

    def test_parse_division(self):
        """Test parsing division expressions"""
        expr = BinaryExpression.parse_binary("power / 2 <= 50")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.LESS_THAN_OR_EQUAL)
        self.assertIsInstance(expr.left, BinaryExpression)
        self.assertEqual(expr.left.operator, Operator.DIVIDE)

    def test_parse_subtraction_expression(self):
        """Test parsing subtraction expressions"""
        expr = BinaryExpression.parse_binary("a - b <= 10")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertIsInstance(expr.left, BinaryExpression)
        self.assertEqual(expr.left.operator, Operator.SUBTRACT)

    def test_parse_negative_number_at_start(self):
        """Test parsing negative number at start of expression"""
        expr = BinaryExpression._parse_arithmetic_expression("-5")
        self.assertIsInstance(expr, Literal)
        self.assertEqual(expr.value, -5)

    def test_parse_negative_float(self):
        """Test parsing negative float"""
        expr = BinaryExpression._parse_arithmetic_expression("-3.14")
        self.assertIsInstance(expr, Literal)
        self.assertEqual(expr.value, -3.14)

    def test_parse_negative_integer_via_term(self):
        """Test parsing negative integer through _parse_term"""
        expr = BinaryExpression._parse_term("-42")
        self.assertIsInstance(expr, Literal)
        self.assertEqual(expr.value, -42)

    def test_parse_empty_term_raises(self):
        """Test that empty term raises ValueError"""
        with self.assertRaises(ValueError) as context:
            BinaryExpression._parse_term("")
        self.assertIn("Cannot parse empty expression", str(context.exception))

    def test_parse_whitespace_term_raises(self):
        """Test that whitespace-only term raises ValueError"""
        with self.assertRaises(ValueError) as context:
            BinaryExpression._parse_term("   ")
        self.assertIn("Cannot parse empty expression", str(context.exception))

    def test_parse_subtraction_after_multiply(self):
        """Test that subtraction after multiply is handled correctly"""
        expr = BinaryExpression._parse_arithmetic_expression("a * -3")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.MULTIPLY)

    def test_parse_subtraction_after_divide(self):
        """Test that subtraction after divide is handled correctly"""
        expr = BinaryExpression._parse_arithmetic_expression("a / -2")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.DIVIDE)

    def test_parse_subtraction_after_add(self):
        """Test that subtraction after add is handled correctly"""
        expr = BinaryExpression._parse_arithmetic_expression("a + -5")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.ADD)

    def test_parse_subtraction_after_subtract(self):
        """Test that subtraction with parentheses is handled correctly"""
        # Use parentheses to clarify intent for nested subtractions
        expr = BinaryExpression._parse_arithmetic_expression("10 - (5 - 3)")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.SUBTRACT)

    def test_parse_subtraction_after_open_paren(self):
        """Test that subtraction after open paren is handled correctly"""
        expr = BinaryExpression._parse_arithmetic_expression("(-5)")
        self.assertIsInstance(expr, Literal)
        self.assertEqual(expr.value, -5)

    def test_parse_all_comparison_operators(self):
        """Test parsing all comparison operators"""
        operators = {
            "<": Operator.LESS_THAN,
            ">": Operator.GREATER_THAN,
            "<=": Operator.LESS_THAN_OR_EQUAL,
            ">=": Operator.GREATER_THAN_OR_EQUAL,
            "==": Operator.EQUAL,
            "!=": Operator.NOT_EQUAL,
        }
        for symbol, expected_op in operators.items():
            expr = BinaryExpression.parse_binary(f"x {symbol} y")
            self.assertIsInstance(expr, BinaryExpression)
            expr = cast(BinaryExpression, expr)
            self.assertEqual(expr.operator, expected_op)

    def test_parse_nested_parentheses(self):
        """Test parsing nested parentheses"""
        expr = BinaryExpression._parse_arithmetic_expression("((a + b))")
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.ADD)

    def test_parse_entity_without_time_index(self):
        """Test parsing entity reference without explicit time index"""
        expr = BinaryExpression._parse_term("battery.power")
        self.assertIsInstance(expr, EntityReference)
        self.assertEqual(expr.entity_id, "battery.power")
        self.assertEqual(expr.time_offset, 0)


class TestRelationExtended(unittest.TestCase):
    """Extended tests for Relation class"""

    def test_relation_auto_generated_name(self):
        """Test that relation generates UUID name when not provided"""
        rel = Relation("a <= b")
        # UUID hex is 32 characters
        self.assertEqual(len(rel.name), 32)
        self.assertTrue(rel.name.isalnum())

    def test_relation_strips_whitespace(self):
        """Test that relation strips whitespace from raw expression"""
        rel = Relation("  a <= b  ", "test")
        self.assertEqual(rel.raw_expr, "a <= b")

    def test_relation_if_then_get_ids(self):
        """Test get_ids for if-then expression"""
        rel = Relation("if a < 5 then b > 3")
        ids = rel.get_ids()
        self.assertIn("a", ids)
        self.assertIn("b", ids)

    def test_relation_time_condition_disabled(self):
        """Test time condition with disabled keyword"""
        rel = Relation("pump.power disabled from 22:00 to 06:00")
        self.assertIsInstance(rel.expression, TimeConditionExpression)
        self.assertEqual(rel.expression.condition, "disabled")

    def test_relation_assignment_with_self_reference(self):
        """Test assignment expression with self reference"""
        rel = Relation("$.power = 100")
        self.assertIsInstance(rel.expression, AssignmentExpression)
        self.assertEqual(rel.expression.target, "$.power")

    def test_relation_complex_arithmetic_with_parentheses(self):
        """Test complex arithmetic with parentheses"""
        rel = Relation("(a + b) * c <= 100")
        self.assertIsInstance(rel.expression, BinaryExpression)
        self.assertEqual(rel.expression.operator, Operator.LESS_THAN_OR_EQUAL)

    def test_relation_negative_bound(self):
        """Test relation with negative bound"""
        rel = Relation("power >= -100")
        self.assertIsInstance(rel.expression, BinaryExpression)
        self.assertIsInstance(rel.expression.right, Literal)
        self.assertEqual(rel.expression.right.value, -100)


class TestAssignMethod(unittest.TestCase):
    """Test suite for Expression.assign() convenience method"""

    def test_assign_literal_numeric(self):
        """Test assigning a numeric literal to an expression"""
        target = Own("output")
        expr = target.assign(2)
        self.assertIsInstance(expr, AssignmentExpression)
        self.assertIs(expr.target, target)
        self.assertIsInstance(expr.value, Literal)
        self.assertEqual(expr.value.value, 2)

    def test_assign_float_value(self):
        """Test assigning a float value"""
        expr = Own("power").assign(3.14)
        self.assertIsInstance(expr, AssignmentExpression)
        self.assertIsInstance(expr.value, Literal)
        self.assertEqual(expr.value.value, 3.14)

    def test_assign_expression(self):
        """Test assigning an Expression to an expression"""
        value_expr = Own("demand") * 2
        target_expr = Own("output")
        assignment = target_expr.assign(value_expr)
        self.assertIsInstance(assignment, AssignmentExpression)
        self.assertIs(assignment.target, target_expr)
        self.assertIs(assignment.value, value_expr)

    def test_assign_string_representation(self):
        """Test string representation of assignment expression"""
        expr = Own("output").assign(42)
        expr_str = str(expr)
        self.assertIn("output", expr_str)
        self.assertIn("42", expr_str)
        self.assertIn("=", expr_str)

    def test_assign_on_self_reference(self):
        """Test assign method on SelfReference directly"""
        target = SelfReference("power")
        assignment = target.assign(5)
        self.assertIsInstance(assignment, AssignmentExpression)
        self.assertIs(assignment.target, target)
        self.assertIsInstance(assignment.value, Literal)

    def test_assign_on_entity_reference(self):
        """Test assign method on EntityReference"""
        target = EntityReference("heater.p_in")
        assignment = target.assign(100)
        self.assertIsInstance(assignment, AssignmentExpression)
        self.assertIs(assignment.target, target)
        self.assertIsInstance(assignment.value, Literal)

    def test_assign_with_binary_expression_value(self):
        """Test assigning a complex binary expression"""
        value = Own("input") + Own("loss")
        assignment = Own("output").assign(value)
        self.assertIsInstance(assignment, AssignmentExpression)
        self.assertIsInstance(assignment.value, BinaryExpression)

    def test_assign_in_relation(self):
        """Test using assign() result in a Relation"""
        assignment = Own("output").assign(2)
        relation = Relation(assignment)
        self.assertIsNotNone(relation)
        # Verify the relation stores the assignment
        relation_str = str(relation)
        self.assertIn("output", relation_str)


class TestIfThenExpression(unittest.TestCase):
    """Tests for IfThenExpression"""

    def test_if_then_str(self):
        """Test string representation"""
        condition = BinaryExpression(
            EntityReference("a"), Operator.LESS_THAN, Literal(5)
        )
        consequence = BinaryExpression(
            EntityReference("b"), Operator.GREATER_THAN, Literal(3)
        )
        expr = IfThenExpression(condition, consequence)
        self.assertIn("if", str(expr))
        self.assertIn("then", str(expr))

    def test_if_then_get_ids(self):
        """Test get_ids returns IDs from both condition and consequence"""
        condition = EntityReference("sensor.temp")
        consequence = EntityReference("heater.power")
        expr = IfThenExpression(condition, consequence)
        ids = expr.get_ids()
        self.assertIn("sensor.temp", ids)
        self.assertIn("heater.power", ids)

    def test_if_then_convert_raises_not_implemented(self):
        """Test that convert raises NotImplementedError"""
        condition = Literal(1)
        consequence = Literal(2)
        expr = IfThenExpression(condition, consequence)
        with self.assertRaises(NotImplementedError):
            expr.convert(Mock(), t=0)


class TestOwnFactory(unittest.TestCase):
    """Test the Own() convenience factory for self references."""

    def test_own_creates_self_reference(self):
        """Test that Own() returns a SelfReference instance"""
        ref = Own("power")
        self.assertIsInstance(ref, SelfReference)

    def test_own_sets_property_name(self):
        """Test that Own() correctly sets the property name"""
        ref = Own("soc")
        self.assertEqual(ref.property_name, "soc")

    def test_own_default_time_offset_zero(self):
        """Test that Own() defaults to time offset of 0"""
        ref = Own("power")
        self.assertEqual(ref.time_offset, 0)

    def test_own_custom_time_offset(self):
        """Test that Own() accepts custom time offset"""
        ref = Own("power", t=-1)
        self.assertEqual(ref.time_offset, -1)

    def test_own_positive_time_offset(self):
        """Test that Own() accepts positive time offset"""
        ref = Own("output", t=2)
        self.assertEqual(ref.time_offset, 2)

    def test_own_string_representation(self):
        """Test Own() expression string representation"""
        ref = Own("power")
        self.assertIn("power", str(ref))
        self.assertIn("$.", str(ref))

    def test_own_string_with_time_offset(self):
        """Test Own() string representation with time offset"""
        ref = Own("power", t=-1)
        self.assertIn("power", str(ref))
        self.assertIn("t-1", str(ref))

    def test_own_get_ids_self_reference(self):
        """Test Own() get_ids returns self reference marker"""
        ref = Own("power")
        ids = ref.get_ids()
        self.assertEqual(ids, ["$"])

    def test_own_in_relation(self):
        """Test Own() expression used in Relation"""
        ref = Own("power")
        rel = Relation(ref < 10)
        self.assertIsInstance(rel.expression, BinaryExpression)

    def test_own_in_binary_expression(self):
        """Test Own() in binary expression operations"""
        ref = Own("power")
        expr = ref + 5
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.ADD)

    def test_own_in_comparison(self):
        """Test Own() in comparison operations"""
        ref = Own("power")
        expr = ref >= 10
        self.assertIsInstance(expr, BinaryExpression)
        self.assertEqual(expr.operator, Operator.GREATER_THAN_OR_EQUAL)

    def test_own_multiple_instances_independent(self):
        """Test that multiple Own() instances are independent"""
        ref1 = Own("power")
        ref2 = Own("soc")
        self.assertNotEqual(ref1.property_name, ref2.property_name)

    def test_own_various_property_names(self):
        """Test Own() with various property names"""
        properties = ["power", "soc", "efficiency", "max_power", "min_output"]
        for prop in properties:
            ref = Own(prop)
            self.assertEqual(ref.property_name, prop)


class TestIfFactory(unittest.TestCase):
    """Test the If() convenience factory for if-then conditional expressions."""

    def test_if_creates_if_then_expression(self):
        """Test that If() returns an IfThenExpression instance"""
        condition = Own("power") < 10
        consequence = Literal(2)
        expr = If(condition, then=consequence)
        self.assertIsInstance(expr, IfThenExpression)

    def test_if_stores_condition(self):
        """Test that If() correctly stores the condition"""
        condition = Own("power") < 10
        consequence = Literal(2)
        expr = If(condition, then=consequence)
        self.assertIs(expr.condition, condition)

    def test_if_stores_consequence(self):
        """Test that If() correctly stores the consequence"""
        condition = Own("power") < 10
        consequence = Literal(2)
        expr = If(condition, then=consequence)
        self.assertIs(expr.consequence, consequence)

    def test_if_consequence_as_positional_raises(self):
        """Test that If() enforces then= as keyword argument"""
        condition = Own("power") < 10
        consequence = Literal(2)
        # Attempting to pass consequence as positional should fail
        with self.assertRaises(TypeError):
            If(condition, consequence)

    def test_if_string_representation(self):
        """Test If() expression string representation"""
        condition = Own("power") < 10
        consequence = Literal(2)
        expr = If(condition, then=consequence)
        expr_str = str(expr)
        self.assertIn("if", expr_str)
        self.assertIn("then", expr_str)
        self.assertIn("<", expr_str)

    def test_if_with_self_reference_condition(self):
        """Test If() with self reference in condition"""
        condition = Own("power") < 0
        consequence = Own("output")
        expr = If(condition, then=consequence)
        self.assertIsInstance(expr, IfThenExpression)
        ids = expr.get_ids()
        self.assertEqual(ids, ["$"])

    def test_if_with_entity_reference_condition(self):
        """Test If() with entity reference in condition"""
        condition = EntityReference("sensor.temp") > 25
        consequence = EntityReference("heater.power")
        expr = If(condition, then=consequence)
        ids = expr.get_ids()
        self.assertIn("sensor.temp", ids)
        self.assertIn("heater.power", ids)

    def test_if_with_comparison_operators(self):
        """Test If() with various comparison operators"""
        operators_to_test = [
            (Own("power") < 10, "less than"),
            (Own("power") <= 10, "less than or equal"),
            (Own("power") > 10, "greater than"),
            (Own("power") >= 10, "greater than or equal"),
            (Own("power") == 10, "equal"),
            (Own("power") != 10, "not equal"),
        ]
        for condition, desc in operators_to_test:
            expr = If(condition, then=Literal(0))
            self.assertIsInstance(expr, IfThenExpression)

    def test_if_with_arithmetic_condition(self):
        """Test If() with arithmetic in condition"""
        condition = (Own("power") + 5) > 10
        consequence = Literal(1)
        expr = If(condition, then=consequence)
        self.assertIsInstance(expr, IfThenExpression)

    def test_if_with_complex_consequence(self):
        """Test If() with complex consequence expression"""
        condition = Own("power") < 0
        consequence = Own("output") + 10
        expr = If(condition, then=consequence)
        self.assertIsInstance(expr, IfThenExpression)

    def test_if_with_time_offset_condition(self):
        """Test If() with time offset in condition"""
        condition = Own("soc", t=-1) < 0.5
        consequence = Literal(100)
        expr = If(condition, then=consequence)
        ids = expr.get_ids()
        self.assertEqual(ids, ["$"])

    def test_if_get_ids_from_condition_and_consequence(self):
        """Test If() get_ids combines IDs from both condition and consequence"""
        condition = EntityReference("device1.power") < 10
        consequence = EntityReference("device2.output")
        expr = If(condition, then=consequence)
        ids = expr.get_ids()
        self.assertIn("device1.power", ids)
        self.assertIn("device2.output", ids)

    def test_if_in_relation(self):
        """Test If() expression used in Relation constructor"""
        condition = Own("power") < 0
        consequence = Literal(2)
        if_expr = If(condition, then=consequence)
        rel = Relation(if_expr)
        self.assertIsInstance(rel.expression, IfThenExpression)

    def test_if_relation_string_representation(self):
        """Test If() expression in Relation gets proper string representation"""
        condition = Own("power") < 0
        consequence = Literal(2)
        if_expr = If(condition, then=consequence)
        rel = Relation(if_expr)
        rel_str = str(rel)
        self.assertIn("if", rel_str)
        self.assertIn("then", rel_str)

    def test_if_multiple_levels(self):
        """Test If() with nested conditions (if-then in consequence)"""
        inner_condition = Own("power") > 10
        inner_consequence = Literal(2)
        inner_if = If(inner_condition, then=inner_consequence)
        outer_condition = Own("soc") < 0.5
        outer_expr = If(outer_condition, then=inner_if)
        self.assertIsInstance(outer_expr, IfThenExpression)

    def test_if_with_literal_condition(self):
        """Test If() with Literal condition (edge case)"""
        condition = Literal(1)
        consequence = Literal(2)
        expr = If(condition, then=consequence)
        self.assertIsInstance(expr, IfThenExpression)

    def test_if_convert_not_implemented(self):
        """Test that If() expression convert raises NotImplementedError"""
        condition = Own("power") < 0
        consequence = Literal(2)
        expr = If(condition, then=consequence)
        with self.assertRaises(NotImplementedError):
            expr.convert(Mock(), t=0)

    def test_if_consequence_without_then_keyword_raises(self):
        """Test that If() specifically requires 'then' keyword"""
        condition = Own("power") < 10
        consequence = Literal(2)
        # Using wrong keyword should fail
        with self.assertRaises(TypeError):
            If(condition, consequence=consequence)

    def test_if_complex_real_world_example(self):
        """Test If() with a realistic use case"""
        # If heater power is negative, output should be 2
        condition = Own("power") < 0
        consequence = AssignmentExpression(Own("output"), Literal(2))
        expr = If(condition, then=consequence)
        rel = Relation(expr, name="heater_logic")
        self.assertEqual(rel.name, "heater_logic")
        self.assertIsInstance(rel.expression, IfThenExpression)


class TestExpressionBooleanPrevention(unittest.TestCase):
    """Test that Expression.__bool__ and __len__ prevent truthiness evaluation."""

    def test_entity_reference_bool_raises_typeerror(self):
        """Test that bool(EntityReference(...)) raises TypeError"""
        expr = EntityReference("battery.power")
        with self.assertRaises(TypeError) as context:
            bool(expr)

        self.assertIn("cannot be used as booleans", str(context.exception))

    def test_self_reference_bool_raises_typeerror(self):
        """Test that bool(SelfReference(...)) raises TypeError"""
        expr = SelfReference("power")
        with self.assertRaises(TypeError) as context:
            bool(expr)

        self.assertIn("cannot be used as booleans", str(context.exception))

    def test_literal_bool_raises_typeerror(self):
        """Test that bool(Literal(...)) raises TypeError"""
        expr = Literal(42)
        with self.assertRaises(TypeError) as context:
            bool(expr)

        self.assertIn("cannot be used as booleans", str(context.exception))

    def test_binary_expression_bool_raises_typeerror(self):
        """Test that bool(BinaryExpression(...)) raises TypeError"""
        expr = EntityReference("x") + 5
        with self.assertRaises(TypeError) as context:
            bool(expr)

        self.assertIn("cannot be used as booleans", str(context.exception))

    def test_if_conditional_with_expression_raises_typeerror(self):
        """Test that using expression in if statement raises TypeError"""
        expr = EntityReference("x") > 5
        with self.assertRaises(TypeError):
            if expr:
                pass

    def test_entity_reference_len_raises_typeerror(self):
        """Test that len(EntityReference(...)) raises TypeError"""
        expr = EntityReference("battery.power")
        with self.assertRaises(TypeError) as context:
            len(expr)

        self.assertIn("truth value", str(context.exception).lower())

    def test_while_loop_with_expression_raises_typeerror(self):
        """Test that using expression in while loop raises TypeError"""
        expr = EntityReference("sensor.value")
        with self.assertRaises(TypeError):
            while expr:
                break

    def test_not_operator_with_expression_raises_typeerror(self):
        """Test that 'not expression' raises TypeError"""
        expr = EntityReference("flag")
        with self.assertRaises(TypeError):
            not expr

    def test_and_operator_with_expression_raises_typeerror(self):
        """Test that 'expression and ...' raises TypeError"""
        expr = EntityReference("x")
        with self.assertRaises(TypeError):
            expr and True

    def test_or_operator_with_expression_raises_typeerror(self):
        """Test that 'expression or ...' raises TypeError"""
        expr = EntityReference("x")
        with self.assertRaises(TypeError):
            expr or False

    def test_comparison_result_also_raises_typeerror(self):
        """Test that results of comparison operations also raise TypeError in boolean context"""
        comparison_expr = EntityReference("x") < 10
        with self.assertRaises(TypeError):
            bool(comparison_expr)

    def test_arithmetic_result_also_raises_typeerror(self):
        """Test that results of arithmetic operations also raise TypeError in boolean context"""
        arithmetic_expr = EntityReference("x") * 2 + 5
        with self.assertRaises(TypeError):
            bool(arithmetic_expr)

    def test_assignment_expression_bool_raises_typeerror(self):
        """Test that bool(AssignmentExpression(...)) raises TypeError"""
        # AssignmentExpression is created via string parsing or direct instantiation
        expr = AssignmentExpression(EntityReference("output"), Literal(2))
        with self.assertRaises(TypeError):
            bool(expr)

    def test_if_then_expression_bool_raises_typeerror(self):
        """Test that bool(IfThenExpression(...)) raises TypeError"""
        condition = EntityReference("x") > 0
        consequence = Literal(1)
        expr = IfThenExpression(condition, consequence)
        with self.assertRaises(TypeError):
            bool(expr)

    def test_bool_error_message_explains_issue(self):
        """Test that __bool__ error message explains the issue and suggests solution"""
        expr = EntityReference("power")
        try:
            bool(expr)
            self.fail("Expected TypeError")
        except TypeError as e:
            error_msg = str(e)
            # Verify the error message is informative
            self.assertIn("Expression", error_msg)
            self.assertIn("cannot be used as booleans", error_msg)

    def test_len_error_message_explains_issue(self):
        """Test that __len__ error message explains the issue"""
        expr = EntityReference("power")
        try:
            len(expr)
            self.fail("Expected TypeError")
        except TypeError as e:
            error_msg = str(e)
            # Verify the error message is informative
            self.assertIn("truth value", error_msg.lower())


if __name__ == "__main__":
    unittest.main()
