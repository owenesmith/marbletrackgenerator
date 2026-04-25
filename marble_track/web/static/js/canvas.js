// Footprint drawer + start/end marker placer on an HTML5 canvas.
// World units = mm. +X right, +Y up. Singleton on window.footprintDrawer.

const GRID_MM = 10;
const CNC_MM = 28 * 25.4;
const CANVAS_PAD = 16;
const SNAP_THRESHOLD_PX = 8;

class FootprintDrawer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.mode = "footprint";      // "footprint" | "start" | "end"
    this.footprint = [];          // [[x, y], …] in mm
    this.footprintClosed = false;
    this.startPoint = null;       // [x, y] or null
    this.endPoint = null;
    this.cursor = null;
    this.hoverSnapFirst = false;

    this._listeners = [];
    this._wireEvents();
    this._computeView();
    this.draw();
    window.addEventListener("resize", () => { this._computeView(); this.draw(); });
  }

  onChange(fn) { this._listeners.push(fn); }
  _fireChange() { for (const fn of this._listeners) fn(this.state()); }

  state() {
    return {
      mode: this.mode,
      footprint: this.footprint.slice(),
      footprintClosed: this.footprintClosed,
      startPoint: this.startPoint ? [...this.startPoint] : null,
      endPoint: this.endPoint ? [...this.endPoint] : null,
    };
  }

  setMode(mode) { this.mode = mode; this.draw(); this._fireChange(); }

  setFootprint(vertices) {
    this.footprint = vertices.map(v => [v[0], v[1]]);
    this.footprintClosed = vertices.length >= 3;
    this.draw(); this._fireChange();
  }
  setStartPoint(xy) { this.startPoint = xy ? [xy[0], xy[1]] : null; this.draw(); this._fireChange(); }
  setEndPoint(xy)   { this.endPoint   = xy ? [xy[0], xy[1]] : null; this.draw(); this._fireChange(); }

  clearFootprint() { this.footprint = []; this.footprintClosed = false; this.draw(); this._fireChange(); }
  clearAll() {
    this.footprint = []; this.footprintClosed = false;
    this.startPoint = null; this.endPoint = null;
    this.draw(); this._fireChange();
  }
  undoLast() {
    if (this.mode === "footprint") {
      if (this.footprintClosed) { this.footprintClosed = false; this.draw(); this._fireChange(); return; }
      if (this.footprint.length === 0) return;
      this.footprint.pop(); this.draw(); this._fireChange();
    } else if (this.mode === "start") {
      this.startPoint = null; this.draw(); this._fireChange();
    } else if (this.mode === "end") {
      this.endPoint = null; this.draw(); this._fireChange();
    }
  }
  closeFootprint() {
    if (this.mode !== "footprint") return;
    if (this.footprint.length < 3) return;
    this.footprintClosed = true;
    this.draw(); this._fireChange();
  }

  // ---- coordinate transforms ----------------------------------------------

  _computeView() {
    const { width, height } = this.canvas;
    this._pxPerMm = Math.min(
      (width - 2 * CANVAS_PAD) / CNC_MM,
      (height - 2 * CANVAS_PAD) / CNC_MM,
    );
    this._originPx = [CANVAS_PAD, height - CANVAS_PAD];
  }
  w2s(x, y) {
    return [this._originPx[0] + x * this._pxPerMm,
            this._originPx[1] - y * this._pxPerMm];
  }
  s2w(px, py) {
    return [(px - this._originPx[0]) / this._pxPerMm,
            (this._originPx[1] - py) / this._pxPerMm];
  }
  snap(v) { return Math.round(v / GRID_MM) * GRID_MM; }

  // ---- events -------------------------------------------------------------

  _wireEvents() {
    const c = this.canvas;
    c.addEventListener("mousemove", e => {
      const { px, py } = this._mousePx(e);
      const [x, y] = this.s2w(px, py);
      this.cursor = [this.snap(x), this.snap(y)];
      this.hoverSnapFirst = this.mode === "footprint" && this._nearFirstVertex(px, py);
      this.draw();
    });
    c.addEventListener("mouseleave", () => { this.cursor = null; this.hoverSnapFirst = false; this.draw(); });
    c.addEventListener("click", e => {
      const { px, py } = this._mousePx(e);
      const [x, y] = this.s2w(px, py);
      const sx = this.snap(x), sy = this.snap(y);
      if (this.mode === "footprint") {
        if (this.footprintClosed) return;
        if (this._nearFirstVertex(px, py) && this.footprint.length >= 3) { this.closeFootprint(); return; }
        this.footprint.push([sx, sy]); this.draw(); this._fireChange();
      } else if (this.mode === "start") {
        this.startPoint = [sx, sy]; this.draw(); this._fireChange();
      } else if (this.mode === "end") {
        this.endPoint = [sx, sy]; this.draw(); this._fireChange();
      }
    });
    c.addEventListener("dblclick", () => { if (this.mode === "footprint") this.closeFootprint(); });
    window.addEventListener("keydown", e => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
      if (e.key === "Enter") { if (this.mode === "footprint") this.closeFootprint(); e.preventDefault(); }
      else if (e.key === "Backspace") { this.undoLast(); e.preventDefault(); }
    });
  }

  _mousePx(e) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      px: (e.clientX - rect.left) * (this.canvas.width / rect.width),
      py: (e.clientY - rect.top)  * (this.canvas.height / rect.height),
    };
  }
  _nearFirstVertex(px, py) {
    if (this.footprint.length < 3 || this.footprintClosed) return false;
    const [fx, fy] = this.w2s(this.footprint[0][0], this.footprint[0][1]);
    return Math.hypot(px - fx, py - fy) < SNAP_THRESHOLD_PX;
  }

  // ---- drawing ------------------------------------------------------------

  draw() {
    const { ctx } = this;
    const { width, height } = this.canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#fafaf5";
    ctx.fillRect(0, 0, width, height);

    this._drawGrid();
    this._drawCncEnvelope();
    this._drawFootprint();
    this._drawPreviewEdge();
    this._drawFootprintVertices();
    this._drawStartEndMarkers();
    this._drawCursor();
  }

  _drawGrid() {
    const { ctx, canvas } = this;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#eee";
    ctx.beginPath();
    for (let x = 0; x <= CNC_MM; x += GRID_MM) {
      const [sx] = this.w2s(x, 0);
      ctx.moveTo(sx, 0); ctx.lineTo(sx, canvas.height);
    }
    for (let y = 0; y <= CNC_MM; y += GRID_MM) {
      const [, sy] = this.w2s(0, y);
      ctx.moveTo(0, sy); ctx.lineTo(canvas.width, sy);
    }
    ctx.stroke();
    ctx.strokeStyle = "#d6d6d6";
    ctx.beginPath();
    for (let x = 0; x <= CNC_MM; x += 100) {
      const [sx] = this.w2s(x, 0);
      ctx.moveTo(sx, 0); ctx.lineTo(sx, canvas.height);
    }
    for (let y = 0; y <= CNC_MM; y += 100) {
      const [, sy] = this.w2s(0, y);
      ctx.moveTo(0, sy); ctx.lineTo(canvas.width, sy);
    }
    ctx.stroke();
  }

  _drawCncEnvelope() {
    const { ctx } = this;
    const [x0, y0] = this.w2s(0, 0);
    const [x1, y1] = this.w2s(CNC_MM, CNC_MM);
    ctx.setLineDash([6, 4]); ctx.strokeStyle = "#888"; ctx.lineWidth = 1.4;
    ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
    ctx.setLineDash([]);
    ctx.fillStyle = "#999"; ctx.font = "11px Menlo, monospace";
    ctx.fillText('CNC 28" × 28"', Math.min(x0, x1) + 6, Math.min(y0, y1) + 14);
  }

  _drawFootprint() {
    if (this.footprint.length === 0) return;
    const { ctx } = this;
    ctx.beginPath();
    for (let i = 0; i < this.footprint.length; i++) {
      const [sx, sy] = this.w2s(this.footprint[i][0], this.footprint[i][1]);
      i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
    }
    if (this.footprintClosed) {
      ctx.closePath();
      ctx.fillStyle = "rgba(241, 220, 170, 0.55)";
      ctx.fill();
    }
    ctx.lineWidth = this.mode === "footprint" ? 2 : 1.3;
    ctx.strokeStyle = "#8a6b27";
    ctx.setLineDash(this.footprintClosed ? [] : [4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  _drawPreviewEdge() {
    if (this.mode !== "footprint" || !this.cursor || this.footprintClosed) return;
    if (this.footprint.length === 0) return;
    const { ctx } = this;
    const last = this.footprint[this.footprint.length - 1];
    const [x0, y0] = this.w2s(last[0], last[1]);
    const [x1, y1] = this.w2s(this.cursor[0], this.cursor[1]);
    ctx.strokeStyle = "#8a6b27"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.setLineDash([]);
  }

  _drawFootprintVertices() {
    const { ctx } = this;
    for (let i = 0; i < this.footprint.length; i++) {
      const [sx, sy] = this.w2s(this.footprint[i][0], this.footprint[i][1]);
      const isFirst = i === 0 && !this.footprintClosed && this.mode === "footprint";
      ctx.beginPath();
      ctx.arc(sx, sy, isFirst ? 5 : 3, 0, Math.PI * 2);
      ctx.fillStyle = (isFirst && this.hoverSnapFirst) ? "#2e7d32" : "#8a6b27";
      ctx.fill();
    }
  }

  _drawStartEndMarkers() {
    this._drawLabeledMarker(this.startPoint, "S", "#1976d2", this.mode === "start");
    this._drawLabeledMarker(this.endPoint,   "E", "#c62828", this.mode === "end");
  }
  _drawLabeledMarker(xy, label, color, highlight) {
    if (!xy) return;
    const { ctx } = this;
    const [sx, sy] = this.w2s(xy[0], xy[1]);
    ctx.beginPath(); ctx.arc(sx, sy, highlight ? 10 : 8, 0, Math.PI * 2);
    ctx.fillStyle = color; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = "bold 11px -apple-system, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(label, sx, sy + 1);
    ctx.textAlign = "start"; ctx.textBaseline = "alphabetic";
  }

  _drawCursor() {
    if (!this.cursor) return;
    const { ctx } = this;
    const [sx, sy] = this.w2s(this.cursor[0], this.cursor[1]);
    ctx.strokeStyle = "#333"; ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.moveTo(sx - 6, sy); ctx.lineTo(sx + 6, sy);
    ctx.moveTo(sx, sy - 6); ctx.lineTo(sx, sy + 6);
    ctx.stroke();
  }
}

const canvasEl = document.getElementById("fp-canvas");
if (canvasEl) {
  window.footprintDrawer = new FootprintDrawer(canvasEl);
}

export { FootprintDrawer };
