from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import pulp
from collections.abc import Iterable

from app.conversion.conversion_utils import (
    create_empty_pulp_var,
    handle_arithmetic_operator,
    handle_comparison_operator,
    is_arithmetic_operator,
    is_comparison_operator,
)
from app.conversion.converter import Converter
from app.conversion.validation_utils import (
    validate_and_normalize_time_range,
    validate_entity_exists,
    handle_time_bounds,
)
from app.infra.quantity import Quantity
from app.infra.relation import (
    AssignmentExpression,
    BinaryExpression,
    EntityReference,
    IfThenExpression,
    Literal,
    Relation,
    SelfReference,
)
from app.infra.timeseries_object import TimeseriesObject
from app.infra.util import TimeSet
from app.infra.logging_setup import get_logger
from app.model.entity import Entity
from app.model.model import Model

if TYPE_CHECKING:
    pass

log = get_logger(__name__)


class PulpConversionResult(dict):
    """Flat result of a PuLP conversion.

    Behaves like the dictionary returned by earlier versions of
    ``convert_model`` (entity quantity keys, relation names and ``time_set``)
    and additionally records which keys hold relation constraints, so callers
    can select them without inspecting value types.

    Use ``copy()`` to duplicate the result; ``dict(result)`` produces a plain
    dictionary and loses the recorded relation names.

    Parameters
    ----------
    *args
        Positional arguments forwarded to ``dict``.
    relation_names : Iterable[str], optional
        Names of the entries that contain relation constraints.
    **kwargs
        Keyword arguments forwarded to ``dict``.
    """

    def __init__(self, *args, relation_names=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.relation_names = list(relation_names)

    def copy(self) -> "PulpConversionResult":
        """Return a shallow copy that preserves the recorded relation names."""
        return PulpConversionResult(self, relation_names=self.relation_names)

    def __copy__(self) -> "PulpConversionResult":
        return self.copy()


class PulpConverter(Converter):
    """
    Converts a Model class object into a PuLP optimization problem and back.

    This converter handles the transformation of energy system models into linear programming
    problems that can be solved using the PuLP optimization library. It converts entities,
    quantities, and relations into PuLP variables and constraints while maintaining temporal
    relationships and handling time series data resampling.

    The converter supports:
    - Time-indexed variables for dynamic optimization
    - Linear constraints between variables
    - Temporal relationships (t-1, t+1 references)
    - Time series data resampling
    - Hierarchical entity structures

    Attributes
    ----------
    DEFAULT_TIME_RANGE_SIZE : int
        Default number of time steps when none is specified (10)

    Notes
    -----
    This converter is designed for linear programming problems only. Non-linear operations
    like variable multiplication or division by variables will raise ValueError.

    Examples
    --------
    >>> converter = PulpConverter()
    >>> model_vars = converter.convert_model(energy_model)
    >>> constraints = model_vars['battery.soc_constraint']
    """

    def __init__(self):
        super().__init__()
        self.__objects: Dict[str, Any] = {}
        self.__current_entity_id: Optional[str] = (
            None  # Track current entity being processed
        )

    def _register_converters(self):
        """
        PulpConverter doesn't need specialized entity converters.
        All entities use the default conversion logic.
        """
        # Intentionally empty - all entities use _convert_entity_default
        pass

    def _convert_entity_default(
        self,
        entity: Entity,
        time_set: Optional[TimeSet] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Convert an Entity's quantities into pulp variables.

        Note: Sub-entity traversal is handled by the base Converter class.
        This method only converts the current entity's quantities.

        Parameters
        ----------
        entity : Entity
            The entity to convert (quantities only, not sub-entities).
        time_set : TimeSet, optional
            TimeSet object containing time configuration (number of steps, frequency, etc.).
            If None, uses the default time range size.

        Returns
        -------
        Dict[str, Any]
            A dictionary containing pulp variables from this entity.
            Keys are in the format 'entity_id.quantity_name'.
        """
        log.debug(f"Using fallback default entity converter for '{entity.id}'")

        # Set current entity context for SelfReference resolution
        self.__current_entity_id = entity.id
        # Convert entity quantities (ONLY this entity, not sub-entities)
        entity_variables = {
            f"{entity.id}.{key}": self.convert_quantity(
                quantity,
                name=f"{entity.id}.{key}",
                time_set=time_set,
            )
            for key, quantity in entity.quantities.items()
        }
        log.debug(
            f"Converted entity '{entity.id}' quantities to variables: {list(entity_variables.keys())}"
        )
        # Note: Sub-entities are handled by base class Converter.convert_entity()
        # Note: Relations are NOT converted here - they are handled in convert_model
        # after all entity variables are collected to avoid incomplete __objects

        return entity_variables

    def _merge_entity_results(self, parent_result: Any, child_result: Any) -> Any:
        """
        Merge converted entity results while rejecting duplicate keys.

        Two entities can end up with the same flat key (for example when
        sub-entities with identical IDs live under different parents). Silently
        overwriting one of them would make relations reference the wrong
        variable, so raise instead.
        """
        if isinstance(parent_result, dict) and isinstance(child_result, dict):
            duplicates = set(parent_result).intersection(child_result)
            if duplicates:
                duplicate_keys = ", ".join(sorted(duplicates))
                raise ValueError(
                    f"Duplicate converted entity key(s): {duplicate_keys}. "
                    "Entity IDs and quantity names must be unique in the flat "
                    "conversion namespace."
                )
            parent_result.update(child_result)
        return parent_result

    def _merge_relation_result(
        self,
        result: PulpConversionResult,
        relation_result: Dict[str, Any],
    ) -> None:
        """
        Merge a converted relation into the result and record its name.

        Relation names become top-level keys in the converted model, so they
        must not collide with entity quantity keys, other relations, or the
        reserved ``time_set`` key. Successfully merged names are recorded on the
        result so ``relation_constraints`` can select them without guessing.
        """
        for key in relation_result:
            if key == "time_set":
                raise ValueError(
                    "Relation name 'time_set' is reserved by the converter. "
                    "Please rename the relation."
                )
            if key in result:
                raise ValueError(
                    f"Duplicate relation name '{key}'. Relation names must be "
                    "unique and must not collide with entity quantity keys."
                )
        result.update(relation_result)
        result.relation_names.extend(relation_result)

    def _convert_entity_relations(
        self,
        entity: Entity,
        time_set: Optional[TimeSet] = None,
        result: Optional[PulpConversionResult] = None,
    ) -> PulpConversionResult:
        """
        Recursively convert relations for an entity and its sub-entities.

        This method should only be called after __objects has been fully populated
        with all entity variables.

        Parameters
        ----------
        entity : Entity
            The entity whose relations to convert
        time_set : TimeSet, optional
            TimeSet object containing time configuration
        result : PulpConversionResult, optional
            Accumulator for converted constraints. If omitted, a new result is
            created.

        Returns
        -------
        PulpConversionResult
            Result containing relation constraints and their names.
        """
        if result is None:
            result = PulpConversionResult()

        # Set current entity context for SelfReference resolution
        self.__current_entity_id = entity.id

        for relation in entity.relations:
            self._merge_relation_result(
                result,
                self.convert_relation(relation, time_set=time_set),
            )

        for _, sub_entity in entity.sub_entities.items():
            self._convert_entity_relations(sub_entity, time_set, result)

        return result

    def _prepare_conversion(
        self, model: Model, **kwargs
    ) -> tuple[TimeSet, Dict[str, Any]]:
        """
        Prepare PuLP conversion by extracting time_set and initializing state.

        Initializes __objects to empty dict for fresh conversion.
        """
        effective_time_set, context = super()._prepare_conversion(model, **kwargs)

        # Reset state for new conversion
        self.__objects = {}
        self.__current_entity_id = None

        context.update({"skip_entities": kwargs.get("skip_entities", set())})
        return effective_time_set, context

    def _convert_entities(
        self, model: Model, time_set: TimeSet, context: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        """
        Convert all model entities to PuLP variables.

        Populates __objects with all entity variables for later relation conversion.
        """
        model_variables = super()._convert_entities(model, time_set, context, **kwargs)

        # Store all entity variables in __objects for relation conversion
        self.__objects = dict(model_variables)

        return model_variables

    def _post_process_conversion(
        self,
        model: Model,
        result: Dict[str, Any],
        time_set: TimeSet,
        context: Dict[str, Any],
        **kwargs,
    ) -> PulpConversionResult:
        """
        Post-processing: Convert all relations to constraints.

        This is the second pass that requires all entity variables to be available.
        Returns a result that records the names of the converted relations.
        """
        if not isinstance(result, PulpConversionResult):
            result = PulpConversionResult(result)

        # Model-level relations have no entity context.
        self.__current_entity_id = None

        for relation in model.relations:
            self._merge_relation_result(
                result,
                self.convert_relation(relation, time_set=time_set),
            )

        skip_entities = context.get("skip_entities", set())

        for _, entity in model.entities.items():
            if type(entity) in skip_entities:
                continue
            self._convert_entity_relations(entity, time_set, result)

        return result

    def _finalize_result(
        self,
        result: Dict[str, Any],
        time_set: TimeSet,
        context: Dict[str, Any],
    ) -> PulpConversionResult:
        """Finalize the conversion result, preserving recorded relation names."""
        result = super()._finalize_result(result, time_set, context)
        if isinstance(result, PulpConversionResult):
            return result
        return PulpConversionResult(result)

    @staticmethod
    def relation_constraints(
        result: Dict[str, Any],
    ) -> Dict[str, List[pulp.LpConstraint]]:
        """Return the relation constraints contained in a ``convert_model`` result.

        ``convert_model`` returns variables, constants and constraints in one
        flat result. The result records which keys hold relation constraints, so
        this method selects them by name instead of inspecting value types. The
        caller is responsible for adding the returned constraints to its own
        ``pulp.LpProblem``.

        Parameters
        ----------
        result : Dict[str, Any]
            Output of ``convert_model``.

        Returns
        -------
        Dict[str, List[pulp.LpConstraint]]
            Mapping of relation name to its per-time-step constraints.

        Raises
        ------
        TypeError
            If ``result`` was not produced by ``PulpConverter.convert_model``.
        """
        if not isinstance(result, PulpConversionResult):
            raise TypeError(
                "relation_constraints() expects the PulpConversionResult "
                "returned by PulpConverter.convert_model()."
            )
        return {name: result[name] for name in result.relation_names}

    def convert_quantity(
        self,
        quantity: Quantity,
        name: str,
        time_set: Optional[TimeSet] = None,
    ) -> Union[List[pulp.LpVariable], Any]:
        """
        Convert the time series data to a format suitable for pulp optimization.

        If the quantity is empty, create an empty pulp variable.
        If the quantity is a Parameter, return its value directly.
        Otherwise, return the values resampled to the specified time range and frequency,
        OR read from run.aligned if available and run_id is set.

        Parameters
        ----------
        quantity : Quantity
            The quantity to convert
        name : str
            The name for the generated variables
        time_set : TimeSet, optional
            TimeSet object containing time configuration. If None, uses default size.

        Returns
        -------
        Union[List[pulp.LpVariable], Any]
            Either a list of PuLP variables (for empty quantities) or the quantity values
        """
        return quantity.convert(self, name=name, time_set=time_set)

    def convert_timeseries_object(
        self,
        timeseries_object: "TimeseriesObject",
        name: str,
        time_set: Optional[TimeSet] = None,
    ) -> Union[List[pulp.LpVariable], Any]:
        """
        Convert a TimeseriesObject to a format suitable for pulp optimization.
        If the timeseries_object is empty, create an empty pulp variable.
        If the timeseries_object has aligned data for the current run, use it directly.
        Otherwise, return the values resampled to the standard time range and frequency.
        Parameters
        ----------
        timeseries_object : TimeseriesObject
            The TimeseriesObject to convert
        name : str
            The name for the generated variables
        time_set : TimeSet, optional
            TimeSet object containing time configuration. If None, uses default size.
        Returns
        -------
        Union[List[pulp.LpVariable], Any]
            Either a list of PuLP variables (for empty timeseries) or the timeseries values
        """
        run = timeseries_object.run(self._current_run_id)

        if timeseries_object.empty():
            return self._create_empty_variable_for_timeseries(name, time_set, run)
        elif run.aligned is not None:
            # Use pre-resampled aligned data (avoids double resampling)
            return run.aligned
        else:
            log.warning(
                f"Quantity '{name}' is not empty but has no aligned data for run_id '{self._current_run_id}'. Attempting to resample raw data."
            )
            time_range = time_set.number_of_time_steps if time_set else None
            freq = time_set.freq if time_set else None
        return timeseries_object.value(time_set=time_range, freq=freq)

    def _create_empty_variable_for_timeseries(
        self, name: str, time_set: Optional[TimeSet], run
    ) -> List[pulp.LpVariable]:
        """
        Create a list of empty PuLP variables for a timeseries quantity.

        The number of variables is determined by the time_set configuration.
        If time_set is None, uses a default number of time steps.

        Parameters
        ----------
        name : str
            The base name for the generated variables
        time_set : TimeSet, optional
            TimeSet object containing time configuration. If None, uses default size.
        run : RunData
            The run data object to store the generated variables

        Returns
        -------
        List[pulp.LpVariable]
            A list of PuLP variables representing the empty timeseries quantity
        """
        num_steps = len(
            validate_and_normalize_time_range(time_set, self.DEFAULT_TIME_RANGE_SIZE)
        )
        run.add_var(name, create_empty_pulp_var(name, num_steps))
        log.debug(
            f"Created empty variable '{name}' with {num_steps} time steps for run_id '{self._current_run_id}'"
        )
        return run._vars[name]

    def convert_relation(
        self,
        relation: Relation,
        entity_variables: Optional[Dict[str, Any]] = None,
        time_set: Optional[TimeSet] = None,
    ) -> Dict[str, List[pulp.LpConstraint]]:
        """
        Convert a Relation to PuLP constraints for each time step.

        This method dynamically assembles relations based on identified entity references
        and operations. For example:
        "battery1.discharge_power(t)<2*battery1.discharge_power(t-1)" becomes:
        for t in time_range:
            constraint = battery1.discharge_power[t] < 2 * battery1.discharge_power[t-1]

        Parameters
        ----------
        relation : Relation
            The relation to convert
        entity_variables : Dict[str, Any], optional
            Dictionary mapping entity IDs to their PuLP variables.
            If provided, updates __objects for backward compatibility.
            When called from convert_model, this is None since __objects is pre-populated.
        time_set : TimeSet, optional
            The TimeSet object containing full time information including time_points.
            Required for TimeConditionExpression conversions.

        Returns
        -------
        Dict[str, List[pulp.LpConstraint]]
            Dictionary containing the constraint name as key and list of constraints as value.

        Raises
        ------
        ValueError
            If any entity referenced in the relation is not found in __objects.
        """
        log.debug(
            f"Converting relation '{relation.name}' with expression: {relation.expression}"
        )
        if entity_variables is not None:
            self.__objects.update(entity_variables)

        # Validate that all required entities exist in __objects
        self._validate_relation_entities(relation)

        # Generate constraints for each time step
        constraints = self._generate_time_step_constraints(relation, time_set)

        if not constraints:
            return {}

        if relation.name in self.__objects:
            raise ValueError(
                f"Relation name '{relation.name}' collides with an entity "
                "quantity key. Please rename the relation."
            )

        return {relation.name: constraints}

    def _validate_relation_entities(self, relation: Relation) -> None:
        """
        Validate that all entities referenced in the relation exist.

        Parameters
        ----------
        relation : Relation
            The relation containing entity references to validate

        Raises
        ------
        ValueError
            If any entity referenced in the relation is not found in the objects dictionary.
        """
        for entity_id in relation.get_ids():
            # Skip validation for self-reference markers as they are resolved at conversion time
            if entity_id == "$":
                continue
            validate_entity_exists(entity_id, self.__objects)

    @staticmethod
    def _is_variable_like(value: Any) -> bool:
        """Return True when a converted quantity represents solver variables."""
        if isinstance(value, (pulp.LpVariable, pulp.LpAffineExpression)):
            return True
        if isinstance(value, (list, tuple)):
            return any(isinstance(item, pulp.LpVariable) for item in value)
        return False

    def _expression_uses_solver_variable(self, expression: Any) -> bool:
        """Check whether an expression references solver variables.

        Unknown expression types are assumed to depend on solver variables.
        """
        if isinstance(expression, Literal):
            return False
        if isinstance(expression, EntityReference):
            return self._is_variable_like(self.__objects.get(expression.entity_id))
        if isinstance(expression, SelfReference):
            if self.__current_entity_id is None:
                return False
            key = f"{self.__current_entity_id}.{expression.property_name}"
            return self._is_variable_like(self.__objects.get(key))
        if isinstance(expression, BinaryExpression):
            return self._expression_uses_solver_variable(
                expression.left
            ) or self._expression_uses_solver_variable(expression.right)
        if isinstance(expression, AssignmentExpression):
            return self._expression_uses_solver_variable(
                expression.target
            ) or self._expression_uses_solver_variable(expression.value)
        if isinstance(expression, IfThenExpression):
            return self._expression_uses_solver_variable(
                expression.condition
            ) or self._expression_uses_solver_variable(expression.consequence)
        return True

    def _generate_time_step_constraints(
        self,
        relation: Relation,
        time_set,
    ) -> List[pulp.LpConstraint]:
        """
        Generate constraints for each time step in the range.

        Parameters
        ----------
        relation : Relation
            The relation to generate constraints for
        time_set : TimeSet or int, optional
            The full TimeSet object (required for TimeConditionExpression) or number of steps

        Returns
        -------
        List[pulp.LpConstraint]
            PuLP constraints, one per time step where the relation produces one.
            Relations that compare only constants are skipped.
        """
        # Get number of time steps from TimeSet or use int directly
        if hasattr(time_set, "number_of_time_steps"):
            num_steps = time_set.number_of_time_steps
        elif isinstance(time_set, int):
            num_steps = time_set
        else:
            num_steps = self.DEFAULT_TIME_RANGE_SIZE

        scalar_only_relation = not self._expression_uses_solver_variable(
            relation.expression
        )

        constraints = []
        skipped_scalar_comparison = False
        for t in range(num_steps):
            constraint = relation.expression.convert(self, t, time_set)
            if constraint is None:
                continue
            if isinstance(constraint, bool) and scalar_only_relation:
                skipped_scalar_comparison = True
                continue
            constraints.append(constraint)

        if skipped_scalar_comparison:
            log.warning(
                f"Relation '{relation.name}' compares only constant values and "
                "does not produce a PuLP constraint; skipping it."
            )

        return constraints

    def convert_entity_reference(
        self,
        entity_ref,
        entity_id: str,
        t: int,
        time_set: Optional[TimeSet] = None,
    ):
        """
        Convert an entity reference to a PuLP variable for the given time step.

        Parameters
        ----------
        entity_ref : EntityReference
            The entity reference object containing time offset information
        entity_id : str
            The entity ID to look up in the variables dictionary
        t : int
            Current time step
        time_set : TimeSet, optional
            TimeSet object (unused here but kept for consistency)

        Returns
        -------
        Union[pulp.LpVariable, Any]
            PuLP variable or expression for the specified time step

        Raises
        ------
        ValueError
            If the entity_id is not found in the objects dictionary.
        """
        actual_time = t + entity_ref.time_offset

        # Handle SelfReference-like entity IDs that start with "$."
        if entity_id.startswith("$."):
            return self.convert_self_reference(entity_ref, entity_id[2:], t, time_set)

        validate_entity_exists(entity_id, self.__objects)
        pulp_var = self.__objects[entity_id]

        return self._get_time_indexed_value(pulp_var, actual_time, entity_id)

    def _get_time_indexed_value(self, pulp_var, actual_time: int, entity_id: str):
        """
        Get the value from a time-indexed variable at the specified time step.

        Parameters
        ----------
        pulp_var : Any
            The PuLP variable or collection to access
        actual_time : int
            The time index to access
        entity_id : str
            The entity ID for error messages

        Returns
        -------
        Any
            The value at the specified time index, or the variable itself if not time-indexed
        """
        if isinstance(pulp_var, Iterable) or hasattr(pulp_var, "__getitem__"):
            try:
                bounded_time = handle_time_bounds(actual_time, pulp_var, entity_id)
                return pulp_var[bounded_time]
            except IndexError:
                log.error(
                    f"Time index {actual_time} out of bounds for variable '{entity_id}'"
                )
                raise

        return pulp_var

    def convert_binary_expression(
        self,
        binary_expr,
        left_result,
        right_result,
        operator,
        t: int,
        time_set: Optional[TimeSet] = None,
    ):
        """
        Convert a binary expression to PuLP constraint or arithmetic operation.

        Parameters
        ----------
        binary_expr : BinaryExpression
            The binary expression object (unused)
        left_result : Any
            Result of the left operand evaluation
        right_result : Any
            Result of the right operand evaluation
        operator : Operator
            The operator to apply between left and right operands
        t : int
            Current time step (unused)
        time_set : TimeSet, optional
            TimeSet object (unused)

        Returns
        -------
        Union[pulp.LpConstraint, pulp.LpExpression]
            PuLP constraint for comparison operators or expression for arithmetic operators

        Raises
        ------
        ValueError
            If the operator is not supported or violates linear programming constraints.
        """

        if is_comparison_operator(operator):
            return handle_comparison_operator(operator, left_result, right_result)
        elif is_arithmetic_operator(operator):
            return handle_arithmetic_operator(operator, left_result, right_result)
        else:
            raise ValueError(f"Unsupported operator: {operator}")

    def convert_self_reference(
        self,
        self_ref,
        property_name: str,
        t: int,
        time_set: Optional[TimeSet] = None,
    ):
        """
        Convert a self reference to a PuLP variable for the given time step.
        Self references ($.property) are resolved to the current entity property.

        Parameters
        ----------
        self_ref : SelfReference
            The self reference object containing time offset information
        property_name : str
            The property name to resolve
        t : int
            Current time step
        time_set : TimeSet, optional
            TimeSet object (unused here but kept for consistency)

        Returns
        -------
        Union[pulp.LpVariable, Any]
            PuLP variable or expression for the specified time step

        Raises
        ------
        ValueError
            If no current entity context is available for resolution.
        """
        # Use current entity context to resolve self reference
        if self.__current_entity_id is None:
            raise ValueError(
                "No current entity context available for SelfReference resolution. "
                "Self references ('$.property') are only valid in relations attached "
                "to an entity; model-level relations must reference entity quantities "
                "explicitly (for example 'battery1.power')."
            )

        # Construct the full entity.property key
        entity_property_key = f"{self.__current_entity_id}.{property_name}"
        validate_entity_exists(entity_property_key, self.__objects)
        pulp_var = self.__objects[entity_property_key]

        # Calculate actual time with offset
        actual_time = t + self_ref.time_offset

        return self._get_time_indexed_value(pulp_var, actual_time, entity_property_key)

    def convert_literal(
        self,
        literal,
        value,
        t: int,
        time_set: Optional[TimeSet] = None,
    ):
        """
        Convert a literal value to its native representation.

        Parameters
        ----------
        literal : Literal
            The literal object (unused)
        value : Any
            The literal value
        t : int
            Current time step (unused)
        time_set : TimeSet, optional
            TimeSet object (unused)

        Returns
        -------
        Any
            The literal value as-is
        """
        return value

    def convert_time_condition_expression(
        self,
        time_condition_expression,
        entity: str,
        condition: str,
        between_time_index,
        t: int,
    ):
        """
        Convert a time condition expression to PuLP constraints based on time windows.

        For 'enabled' conditions, the entity variable is constrained to be non-zero
        within the time window and zero outside it. For 'disabled' conditions,
        the opposite applies.

        Parameters
        ----------
        time_condition_expression : TimeConditionExpression
            The time condition expression object
        entity : str
            The entity ID (e.g., 'heater1.p_in')
        condition : str
            The condition type ('enabled', 'disabled', etc.)
        between_time_index : array-like
            Index array of time steps that fall within the time window
        t : int
            Current time step
        """
        if condition == "enabled" and not between_time_index[t]:
            return (
                self.convert_entity_reference(EntityReference(entity, 0), entity, t)
                == 0
            )
        if condition == "disabled" and between_time_index[t]:
            return (
                self.convert_entity_reference(EntityReference(entity, 0), entity, t)
                == 0
            )
        return None

    def _extract_entity_quantity_names(self, variable_name: str) -> tuple[str, str]:
        """
        Extract entity ID and quantity name from a PuLP variable name.

        Variables are named as 'entity_id.quantity_name_t0', 'entity_id.quantity_name_t1', etc.
        This method extracts the entity_id and quantity_name components.

        Parameters
        ----------
        variable_name : str
            The variable name to parse (e.g., 'battery1.soc_t0')

        Returns
        -------
        tuple[str, str]
            (entity_id, quantity_name) tuple
        """
        entity_id = variable_name.rsplit(".", 1)[0]
        qty_name = variable_name.rsplit(".", 1)[1].rsplit("_", 1)[0]
        return entity_id, qty_name

    def convert_back(
        self,
        model: Model,
        problem: pulp.LpProblem,
        pulp_variables: dict,
        run_id: str,
        **kwargs,
    ) -> None:
        """Extract solved optimization values and store directly into model run data.

        Maps optimization results from flat PuLP variable format ('entity_id.qty_name_tX')
        into TimeSeriesObject._runs[run_id].result.

        Parameters
        ----------
        model : Model
            The model object containing TimeSeriesObjects
        problem : pulp.LpProblem
            The solved PuLP optimization problem
        pulp_variables : dict
            Dictionary mapping 'entity_id.quantity_name' to lists of PuLP variables
        run_id : str, optional
            Unique identifier for this run. Must be provided in kwargs as 'run_id'.
        time_set : TimeSet, optional
            TimeSet object containing time configuration. If not provided (or not
            provided in kwargs as 'time_set'), uses model.time_set. Must have
            'time_points' attribute.
        **kwargs
            Additional parameters (unused)

        Raises
        ------
        ValueError
            If time_set is missing or invalid
        """
        log.info(f"Extracting results to run {run_id}")

        time_set = kwargs.get("time_set") or model.time_set
        modified_variables = {}

        for variable in problem.variables():
            try:
                entity_id, qty_name = self._extract_entity_quantity_names(variable.name)
                # Skip non-variable entries (e.g., constraint names without '.' separation)
                if entity_id and qty_name:
                    modified_variables[f"{entity_id}.{qty_name}"] = (
                        entity_id,
                        qty_name,
                    )
            except (IndexError, ValueError) as e:
                log.debug(f"Skipped variable '{variable.name}': {e}")
                continue

        log.debug(f"Found {len(modified_variables)} variables to update")

        # Extract and store results in TimeSeriesObject._runs
        updated_count = 0
        failed_count = 0

        for full_name, (entity_id, qty_name) in modified_variables.items():
            try:
                # Retrieve entity from model
                entity = model[entity_id]

                # Check if quantity exists
                if qty_name not in entity.quantities:
                    log.warning(
                        f"Quantity '{qty_name}' not found in entity '{entity_id}'"
                    )
                    failed_count += 1
                    continue

                quantity = entity.quantities[qty_name]

                # Only store results for TimeSeriesObjects
                if not isinstance(quantity, TimeseriesObject):
                    log.debug(f"Skipping non-TimeSeries quantity '{full_name}'")
                    continue

                # Extract optimization values for all time steps
                if full_name not in pulp_variables:
                    log.warning(
                        f"Variable '{full_name}' not found in optimization results"
                    )
                    failed_count += 1
                    continue

                optimized_values = [var.value() for var in pulp_variables[full_name]]

                # Store results in run data (not in raw quantity)
                run = quantity.run(run_id)
                run.result = optimized_values
                log.debug(
                    f"Stored result for '{full_name}' ({time_set.number_of_time_steps} steps) in run {run_id}"
                )
                updated_count += 1

            except KeyError as e:
                log.warning(f"Entity '{entity_id}' not found in model: {e}")
                failed_count += 1
            except (IndexError, TypeError) as e:
                log.warning(f"Failed to extract values for '{full_name}': {e}")
                failed_count += 1

        # Log summary
        total = updated_count + failed_count
        if total > 0:
            success_rate = 100 * updated_count / total
            log.info(
                f"Results extraction complete: {updated_count}/{total} quantities stored "
                f"({success_rate:.0f}% success) in run {run_id}"
            )
        else:
            log.info("No quantities to extract in results extraction")
