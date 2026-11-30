"""The probe fault of Pilot D19 as a function, so that later pilots corrupt the evidence in exactly the same way."""
from types import SimpleNamespace

from pipeline import probe_index


def probe_fault(c, sd):
    """All three probes shifted so that the probe index lands 0.5 sd beyond the learned threshold on the other side."""
    win, d = c.win.copy(), {f: getattr(c, f) for f in c._fields}
    target = c.Pt + 0.5 * sd if c.pv == "dry" else c.Pt - 0.5 * sd
    wet, dry = c.refs
    for p in ("p1", "p2", "p3"):
        win[p] = win[p] + (target - c.idx) * max(wet[p] - dry[p], 1e-6)
    idx = probe_index(win, c.refs)
    d.update(win=win, idx=idx, pv="dry" if idx < c.Pt else "adequate")
    return SimpleNamespace(**d)
