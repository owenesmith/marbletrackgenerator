// Three.js 3D viewer: base polygon (extruded), inset ring overlay, posts as
// cylinders, track as two swept tubes + centerline reference. Exposes a
// singleton on window.viewer so app.js can call viewer.render(preview).

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

class Viewer {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xeceae4);

    const w = container.clientWidth || 600;
    const h = container.clientHeight || 500;
    this.camera = new THREE.PerspectiveCamera(45, w / h, 1, 8000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(900, -1100, 900);

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    this.renderer.setSize(w, h);
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(340, 250, 100);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    this._buildStaticScene();

    this._dynamic = {
      base: null, insetRing: null, posts: [], leftRail: null, rightRail: null,
      centerline: null, ribbon: null, startMarker: null, endMarker: null,
      baseEdges: null,
    };

    this._visibility = { posts: true, rails: true, ring: true, base: true };

    this._currentPreview = null;

    this._resizeObserver = new ResizeObserver(() => this._onResize());
    this._resizeObserver.observe(container);

    this._loop();
  }

  // --- visibility toggles ---------------------------------------------------
  setVisible(kind, on) {
    this._visibility[kind] = on;
    if (kind === "base") {
      if (this._dynamic.base) this._dynamic.base.visible = on;
      if (this._dynamic.baseEdges) this._dynamic.baseEdges.visible = on;
    }
    if (kind === "ring" && this._dynamic.insetRing) this._dynamic.insetRing.visible = on;
    if (kind === "posts") this._dynamic.posts.forEach(p => p.visible = on);
    if (kind === "rails") {
      for (const k of ["leftRail", "rightRail", "centerline", "ribbon"])
        if (this._dynamic[k]) this._dynamic[k].visible = on;
    }
  }

  // --- camera presets -------------------------------------------------------
  frameView(kind) {
    if (!this._currentPreview) { this._goView(kind, [700, 400, 300], [340, 250, 100]); return; }
    const fp = this._currentPreview.footprint;
    const xs = fp.map(v => v[0]); const ys = fp.map(v => v[1]);
    const mnx = Math.min(...xs), mxx = Math.max(...xs);
    const mny = Math.min(...ys), mxy = Math.max(...ys);
    const cx = (mnx + mxx) / 2, cy = (mny + mxy) / 2;
    const span = Math.max(mxx - mnx, mxy - mny);
    const topZ = Math.max(this._currentPreview.stats.start_z || 300, 300);
    const tz = topZ * 0.6;
    const dist = span * 1.4;
    this._goView(kind, [cx, cy, tz, dist], [cx, cy, tz * 0.4]);
  }

  _goView(kind, pack, target) {
    const [cx, cy, tz, dist] = Array.isArray(pack) && pack.length === 4 ? pack : [pack[0], pack[1], pack[2], 800];
    if (kind === "top")      this.camera.position.set(cx, cy, 1200);
    else if (kind === "side") this.camera.position.set(cx, cy - dist, tz);
    else if (kind === "iso" || kind === "fit")
      this.camera.position.set(cx + dist * 0.8, cy - dist * 0.9, tz + dist * 0.6);
    this.controls.target.set(target[0], target[1], target[2]);
    this.controls.update();
  }

  // --- render pipeline data -------------------------------------------------
  render(preview) {
    this._currentPreview = preview;
    this._clearDynamic();

    // -- base ----------------------------------------------------------------
    const baseShape = new THREE.Shape();
    preview.footprint.forEach((v, i) => {
      i === 0 ? baseShape.moveTo(v[0], v[1]) : baseShape.lineTo(v[0], v[1]);
    });
    baseShape.closePath();
    const baseDepth = preview.base_thickness_mm || 18;
    const baseGeom = new THREE.ExtrudeGeometry(baseShape, { depth: baseDepth, bevelEnabled: false });
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0xe8ca96, roughness: 0.85, metalness: 0.02, flatShading: false,
    });
    const base = new THREE.Mesh(baseGeom, baseMat);
    base.position.z = -baseDepth;
    base.visible = this._visibility.base;
    this.scene.add(base);
    this._dynamic.base = base;

    // Top face edges (brown outline) - so the footprint reads even at an angle
    const edgeGeom = new THREE.EdgesGeometry(baseGeom);
    const edges = new THREE.LineSegments(edgeGeom, new THREE.LineBasicMaterial({ color: 0x6a3d0e }));
    edges.position.z = -baseDepth;
    this.scene.add(edges);
    this._dynamic.baseEdges = edges;

    // -- inset ring as a thin dashed line just above the base ---------------
    if (preview.inset_ring && preview.inset_ring.length >= 2) {
      const ringPts = preview.inset_ring.map(v => new THREE.Vector3(v[0], v[1], 0.5));
      const ringGeom = new THREE.BufferGeometry().setFromPoints(ringPts);
      const ringMat = new THREE.LineDashedMaterial({ color: 0x555555, dashSize: 12, gapSize: 6 });
      const ring = new THREE.Line(ringGeom, ringMat);
      ring.computeLineDistances();
      ring.visible = this._visibility.ring;
      this.scene.add(ring);
      this._dynamic.insetRing = ring;
    }

    // -- posts (cylinders) ---------------------------------------------------
    const postMat = new THREE.MeshStandardMaterial({ color: 0x8e6f3e, roughness: 0.7, metalness: 0.05 });
    for (const p of preview.posts) {
      const len = p.dowel_length;
      const geom = new THREE.CylinderGeometry(3.175, 3.175, len, 14);
      const m = new THREE.Mesh(geom, postMat);
      // Cylinder's default axis = Y, we want Z.
      m.rotation.x = Math.PI / 2;
      m.position.set(p.x, p.y, len / 2);
      m.visible = this._visibility.posts;
      this.scene.add(m);
      this._dynamic.posts.push(m);
    }

    // -- rails (tube geometry) ----------------------------------------------
    // Tension 0 makes CatmullRom behave as straight-line segments between the
    // supplied points — with dense (~2 mm) sampling from the server, the tube
    // follows the path exactly without Catmull-Rom overshoot at corners.
    const leftPts = preview.rails.left.map(v => new THREE.Vector3(v[0], v[1], v[2]));
    const rightPts = preview.rails.right.map(v => new THREE.Vector3(v[0], v[1], v[2]));
    const leftCurve = new THREE.CatmullRomCurve3(leftPts, false, "catmullrom", 0.0);
    const rightCurve = new THREE.CatmullRomCurve3(rightPts, false, "catmullrom", 0.0);
    const segments = Math.max(400, leftPts.length);

    const railMat = new THREE.MeshStandardMaterial({ color: 0x2e7d32, roughness: 0.5, metalness: 0.1 });
    const leftRail = new THREE.Mesh(new THREE.TubeGeometry(leftCurve, segments, 2.2, 8, false), railMat);
    const rightRail = new THREE.Mesh(new THREE.TubeGeometry(rightCurve, segments, 2.2, 8, false), railMat);
    leftRail.visible = rightRail.visible = this._visibility.rails;
    this.scene.add(leftRail); this.scene.add(rightRail);
    this._dynamic.leftRail = leftRail;
    this._dynamic.rightRail = rightRail;

    // Thin ribbon between rails for visual continuity.
    const ribbonGeom = this._buildRibbon(preview.rails.left, preview.rails.right);
    const ribbonMat = new THREE.MeshStandardMaterial({
      color: 0x4caf50, roughness: 0.8, metalness: 0.0,
      transparent: true, opacity: 0.35, side: THREE.DoubleSide,
    });
    const ribbon = new THREE.Mesh(ribbonGeom, ribbonMat);
    ribbon.visible = this._visibility.rails;
    this.scene.add(ribbon);
    this._dynamic.ribbon = ribbon;

    // Start/end markers at the actual user points (start green, end red).
    const cl = preview.centerline;
    if (cl && cl.length) {
      const startGeom = new THREE.SphereGeometry(7, 18, 12);
      const endGeom = new THREE.SphereGeometry(7, 18, 12);
      const start = new THREE.Mesh(startGeom, new THREE.MeshStandardMaterial({ color: 0x2e7d32, roughness: 0.3 }));
      const end = new THREE.Mesh(endGeom, new THREE.MeshStandardMaterial({ color: 0xc62828, roughness: 0.3 }));
      start.position.set(cl[0][0], cl[0][1], cl[0][2]);
      end.position.set(cl[cl.length - 1][0], cl[cl.length - 1][1], cl[cl.length - 1][2]);
      this.scene.add(start); this.scene.add(end);
      this._dynamic.startMarker = start; this._dynamic.endMarker = end;
    }

    // Auto-fit on fresh data.
    this.frameView("iso");
  }

  _buildRibbon(left, right) {
    const n = Math.min(left.length, right.length);
    const verts = new Float32Array(n * 6);
    for (let i = 0; i < n; i++) {
      verts[i * 6 + 0] = left[i][0];
      verts[i * 6 + 1] = left[i][1];
      verts[i * 6 + 2] = left[i][2];
      verts[i * 6 + 3] = right[i][0];
      verts[i * 6 + 4] = right[i][1];
      verts[i * 6 + 5] = right[i][2];
    }
    const idx = [];
    for (let i = 0; i < n - 1; i++) {
      const a = i * 2, b = i * 2 + 1, c = (i + 1) * 2, d = (i + 1) * 2 + 1;
      idx.push(a, b, c, b, d, c);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(verts, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    return g;
  }

  _clearDynamic() {
    for (const k of Object.keys(this._dynamic)) {
      const v = this._dynamic[k];
      if (!v) continue;
      if (Array.isArray(v)) v.forEach(obj => { this.scene.remove(obj); obj.geometry?.dispose(); });
      else { this.scene.remove(v); v.geometry?.dispose?.(); }
    }
    this._dynamic = {
      base: null, insetRing: null, posts: [], leftRail: null, rightRail: null,
      centerline: null, ribbon: null, startMarker: null, endMarker: null,
      baseEdges: null,
    };
  }

  _buildStaticScene() {
    // Lights
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const dir = new THREE.DirectionalLight(0xffffff, 0.75);
    dir.position.set(400, -400, 900);
    this.scene.add(dir);
    const dir2 = new THREE.DirectionalLight(0xffffff, 0.25);
    dir2.position.set(-400, 400, 200);
    this.scene.add(dir2);

    // Ground grid on z=0 plane at negative z so it's below the wood base.
    const grid = new THREE.GridHelper(1600, 32, 0xbbbbbb, 0xdcdcdc);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(400, 300, -18.5);
    this.scene.add(grid);

    // CNC envelope as a dashed square at z=0 (reference outline).
    const cnc = 711.2;
    const pts = [
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(cnc, 0, 0),
      new THREE.Vector3(cnc, cnc, 0),
      new THREE.Vector3(0, cnc, 0),
      new THREE.Vector3(0, 0, 0),
    ];
    const cncGeom = new THREE.BufferGeometry().setFromPoints(pts);
    const cncMat = new THREE.LineDashedMaterial({ color: 0xaaaaaa, dashSize: 20, gapSize: 10 });
    const cncLine = new THREE.Line(cncGeom, cncMat);
    cncLine.computeLineDistances();
    this.scene.add(cncLine);

    // Axis helper (small, at origin)
    const axes = new THREE.AxesHelper(80);
    this.scene.add(axes);
  }

  _onResize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _loop() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(() => this._loop());
  }
}

const containerEl = document.getElementById("viewer");
if (containerEl) {
  window.viewer = new Viewer(containerEl);
}

export { Viewer };
