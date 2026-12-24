"""Serializable result layout. Pages are identified by queue keys, never translated titles."""

WAVE = "__waveform__"
SUMMARY = "__analysis_result_summary__"


def group(keys, active=None):
    keys = list(keys)
    return {"tabs": keys, "active": active if active in keys else next(iter(keys), None)}


def split(axis, first, second):
    return {"axis": axis, "children": [first, second], "sizes": [1, 1]}


def groups(node):
    if "tabs" in node:
        yield node
    else:
        for child in node["children"]:
            yield from groups(child)


def preset(mode, keys):
    """Fill available cells first, then distribute extra tabs in queue order."""
    count = min(len(keys), {"merge": 1, "h": 2, "v": 2, "grid": 4}[mode])
    cells = [group(keys[i::count]) for i in range(count)]
    if count <= 1:
        return cells[0] if cells else group([])
    if count == 2:
        return split("v" if mode == "v" else "h", *cells)
    bottom = cells[2] if count == 3 else split("h", *cells[2:])
    return split("v", split("h", *cells[:2]), bottom)


def reconcile(state, keys, initial):
    """Discard stale/duplicate keys, prune empty panes, and append new analyses."""
    remaining = dict.fromkeys(keys)
    if not state:
        return {"root": group(keys, initial), "floats": [], "hidden": []}

    def take(items):
        found = []
        for key in items:
            if key in remaining:
                found.append(key)
                del remaining[key]
        return found

    def visit(node, depth=0):
        if depth > 32:
            raise ValueError("Invalid layout depth")
        if "tabs" in node:
            tabs = take(node["tabs"])
            return group(tabs, node["active"]) if tabs else None
        a, b = node["children"]
        a, b = visit(a, depth + 1), visit(b, depth + 1)
        if not a or not b:
            return a or b
        result = split(node["axis"], a, b)
        if node["axis"] not in ("h", "v"):
            raise ValueError("Invalid splitter")
        x, y = node["sizes"]
        if all(isinstance(n, int) and 0 < n < 100000 for n in (x, y)):
            result["sizes"] = [x, y]
        return result

    try:
        root = visit(state["root"]) or group([])
        floats = []
        for item in state["floats"]:
            pane = visit(item)
            if pane:
                x, y, w, h = item["rect"]
                if "tabs" not in pane or not all(isinstance(i, int) and abs(i) < 100000 for i in (x, y, w, h)):
                    raise ValueError("Invalid floating group")
                pane["rect"] = [x, y, w, h]
                floats.append(pane)
        hidden = take(state["hidden"])
        first = next(groups(root))
        first["tabs"].extend(remaining)
        if not first["tabs"]:
            if hidden:
                first["tabs"].append(hidden.pop(0))
            elif floats:
                first["tabs"].extend(floats.pop(0)["tabs"])
        if not first["active"]:
            first["active"] = first["tabs"][0]
        return {"root": root, "floats": floats, "hidden": hidden}
    except (KeyError, ValueError, TypeError, IndexError):
        return {"root": group(keys, initial), "floats": [], "hidden": []}
