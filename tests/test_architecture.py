"""AST-based architecture guardrail tests for rocm-evidence-matrix."""

import ast
from collections import defaultdict
from pathlib import Path
import unittest


PACKAGE_NAME = "rocm_evidence_matrix"
PACKAGE_ROOT = Path(__file__).resolve().parents[1] / PACKAGE_NAME

ALLOWED_CYCLES: frozenset[tuple[str, ...]] = frozenset()
ALLOWED_PRIVATE_IMPORTS: frozenset[tuple[str, str, str]] = frozenset()


def _module_map():
    modules = {}
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(PACKAGE_ROOT).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join([PACKAGE_NAME, *parts]) if parts else PACKAGE_NAME
        modules[name] = path
    return modules


def _scan_imports():
    modules = _module_map()
    edges = defaultdict(set)
    private_imports = set()
    for mod, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == PACKAGE_NAME or alias.name.startswith(f"{PACKAGE_NAME}."):
                        edges[mod].add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = mod.split(".")
                    if path.name != "__init__.py":
                        base = base[:-1]
                    if node.level > 1:
                        base = base[: -(node.level - 1)]
                    target = ".".join(base + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                if target == PACKAGE_NAME or target.startswith(f"{PACKAGE_NAME}."):
                    edges[mod].add(target)
                    for alias in node.names:
                        if alias.name.startswith("_") and not alias.name.startswith("__"):
                            private_imports.add((mod, target, alias.name))
                        sub = f"{target}.{alias.name}"
                        if sub in modules:
                            edges[mod].add(sub)
    return modules, edges, private_imports


def _canonical_cycles(modules, edges):
    visited = set()
    stack = []
    on_stack = set()
    cycles = set()

    def dfs(node):
        visited.add(node)
        stack.append(node)
        on_stack.add(node)
        for neighbor in sorted(edges.get(node, ())):
            if neighbor not in modules:
                continue
            if neighbor not in visited:
                dfs(neighbor)
            elif neighbor in on_stack:
                cycle = stack[stack.index(neighbor):]
                min_index = min(range(len(cycle)), key=cycle.__getitem__)
                cycles.add(tuple(cycle[min_index:] + cycle[:min_index]))
        stack.pop()
        on_stack.remove(node)

    for module in sorted(modules):
        if module not in visited:
            dfs(module)
    return cycles


class ArchitectureGuardrailTests(unittest.TestCase):
    def test_no_unapproved_circular_dependencies(self):
        modules, edges, _ = _scan_imports()
        cycles = _canonical_cycles(modules, edges)
        self.assertEqual(cycles, set(ALLOWED_CYCLES))

    def test_no_unapproved_cross_module_private_imports(self):
        _, _, private_imports = _scan_imports()
        self.assertEqual(private_imports, set(ALLOWED_PRIVATE_IMPORTS))

    def test_core_models_do_not_import_orchestrators(self):
        _, edges, _ = _scan_imports()
        core_modules = {
            f"{PACKAGE_NAME}.{name}"
            for name in (
                "documentation",
                "integration",
                "paths",
                "persistence",
                "provenance",
                "simple_index",
                "v2",
                "validation",
                "version_history",
            )
        }
        orchestrator_modules = {
            f"{PACKAGE_NAME}.{name}"
            for name in ("bundle", "catalog", "check", "cli", "collect")
        }
        violations = [
            (mod, dep)
            for mod in sorted(core_modules)
            for dep in sorted(edges.get(mod, ()))
            if dep in orchestrator_modules
        ]
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
