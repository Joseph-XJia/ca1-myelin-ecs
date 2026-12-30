# -*- coding: utf-8 -*-
"""Rules of the assembled figures, applied to every matplotlib figure without touching the panel scripts.
Active only with ASM_ON=1 and this folder on PYTHONPATH.
  * no text below ASM_MIN_PT (7) points; sub- and superscripts follow their base text
  * PNG at ASM_DPI (900)
  * ASM_SIZE, JSON {file-stem pattern: [width, height]} in inches (null keeps one of them): final size of figures saved with
    bbox_inches="tight"; the canvas is changed until the tight box has that size, so fonts and line widths are not scaled
"""
import os
if os.environ.get("ASM_ON") == "1":
    import fnmatch, json
    import matplotlib.figure, matplotlib.text
    MIN, DPI = float(os.environ.get("ASM_MIN_PT", "7")), int(os.environ.get("ASM_DPI", "900"))
    SIZE = json.loads(os.environ.get("ASM_SIZE", "") or "{}")
    _save = matplotlib.figure.Figure.savefig

    def _final(fig, kw):
        fig.canvas.draw()
        b = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=kw.get("bbox_extra_artists"))
        p = float(kw.get("pad_inches", matplotlib.rcParams["savefig.pad_inches"]))
        return b.width + 2 * p, b.height + 2 * p

    def savefig(self, fname, *a, **kw):
        for t in self.findobj(matplotlib.text.Text):
            if t.get_text() and t.get_fontsize() < MIN - 1e-6:
                t.set_fontsize(MIN)
        name = os.fspath(fname) if isinstance(fname, (str, os.PathLike)) else ""
        if name.lower().endswith(".png"):
            kw["dpi"] = DPI
        stem = os.path.splitext(os.path.basename(name))[0]
        want = next((v for k, v in SIZE.items() if fnmatch.fnmatch(stem, k)), None)
        if want and kw.get("bbox_inches") == "tight" and not getattr(self, "_asm_fitted", False):
            old = self.dpi; self.set_dpi(300)
            for _ in range(14):
                w, h = _final(self, kw); W, H = self.get_size_inches()
                dw, dh = (want[0] - w if want[0] else 0), (want[1] - h if want[1] else 0)
                if abs(dw) < .004 and abs(dh) < .004: break
                self.set_size_inches(max(.4, W + dw), max(.4, H + dh))
                if self.get_layout_engine() is None and getattr(self, "_asm_tl", False): self.tight_layout()
            else: print(f"[asm] {stem}: size {want} not reached ({w:.3f} x {h:.3f})")
            self.set_dpi(old); self._asm_fitted = True
        return _save(self, fname, *a, **kw)

    matplotlib.figure.Figure.savefig = savefig
