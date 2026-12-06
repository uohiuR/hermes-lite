"""Typed Python tools and OpenAI function-tool dispatch."""

import inspect
import json
import types
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints


def _json_type(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        values = list(args)
        base = type(values[0]) if values else str
        result = _json_type(base)
        result["enum"] = values
        return result
    if origin in (Union, types.UnionType):
        non_null = [item for item in args if item is not type(None)]
        return _json_type(non_null[0]) if len(non_null) == 1 else {"anyOf": [_json_type(x) for x in non_null]}
    if origin in (list, tuple, set):
        return {"type": "array", "items": _json_type(args[0] if args else Any)}
    if origin is dict:
        return {"type": "object", "additionalProperties": _json_type(args[1] if len(args) > 1 else Any)}
    if inspect.isclass(annotation) and issubclass(annotation, Enum):
        return {"type": "string", "enum": [item.value for item in annotation]}
    return {str: {"type": "string"}, int: {"type": "integer"}, float: {"type": "number"},
            bool: {"type": "boolean"}, Any: {}}.get(annotation, {"type": "string"})


def _parameter_descriptions(doc: str) -> dict[str, str]:
    result: dict[str, str] = {}
    current: str | None = None
    in_args = False
    for line in doc.splitlines():
        stripped = line.strip()
        heading = stripped.lower()
        if heading in {"args:", "arguments:", "parameters:"}:
            in_args = True
            continue
        if heading in {"returns:", "raises:", "examples:", "notes:"}:
            in_args = False
        if not in_args:
            continue
        if in_args and stripped:
            if ":" in stripped:
                name, description = stripped.split(":", 1)
                current = name.split("(", 1)[0].strip()
                result[current] = description.strip()
            elif current:
                result[current] += " " + stripped
    return result


def from_callable(handler: Callable[..., Any], *, name: str | None = None,
                  description: str | None = None) -> "Tool":
    signature = inspect.signature(handler)
    try:
        hints = get_type_hints(handler)
    except (NameError, TypeError):
        hints = {}
    parameters: dict[str, Any] = {}
    required: list[str] = []
    doc = inspect.getdoc(handler) or ""
    descriptions = _parameter_descriptions(doc)
    for param_name, param in signature.parameters.items():
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL,
                          inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"Tool parameter {param_name!r} must be keyword-callable")
        schema = _json_type(hints.get(param_name, param.annotation))
        if param_name in descriptions:
            schema["description"] = descriptions[param_name]
        parameters[param_name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
    schema = {"type": "object", "properties": parameters, "additionalProperties": False}
    if required:
        schema["required"] = required
    return Tool(name or handler.__name__, description or doc.split("\n\n", 1)[0], schema, handler)


@dataclass
class Tool:
    """A callable and its JSON schema representation."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def openai_schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name,
                "description": self.description, "parameters": self.parameters}}


def tool(function: Callable[..., Any] | None = None, *, name: str | None = None,
         description: str | None = None) -> Any:
    """Mark a function as a model-callable tool while leaving it directly callable."""
    def decorate(handler: Callable[..., Any]) -> Callable[..., Any]:
        handler.__hermes_tool__ = from_callable(handler, name=name, description=description)
        return handler
    return decorate(function) if function is not None else decorate


class ToolRegistry:
    """Registers tools, exports schemas, and converts all dispatch failures to JSON."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, item: Tool | Callable[..., Any]) -> Tool:
        definition = item if isinstance(item, Tool) else getattr(item, "__hermes_tool__", None)
        if definition is None:
            definition = from_callable(item)
        if definition.name in self._tools:
            raise ValueError(f"Tool {definition.name!r} is already registered")
        self._tools[definition.name] = definition
        return definition

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [item.openai_schema() for item in self._tools.values()]

    def call(self, name: str, arguments: str | dict[str, Any]) -> str:
        definition = self.get(name)
        if definition is None:
            return json.dumps({"success": False, "error": f"Unknown tool: {name}"})
        try:
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(parsed, dict):
                raise ValueError("Tool arguments must be a JSON object")
            result = definition.handler(**parsed)
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False, default=str)
        except Exception as exc:
            return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)