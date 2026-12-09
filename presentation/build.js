const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/d0ef036c-b19f-452f-912f-a0e3c0ef0f61_4c885c28-8070-4401-94f1-292c238a8648/pptx/scripts/apply_theme.js");
const IMG = "/home/claude/deck/img/";

const THEME = {
  name: "UH Radar",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "2A2A2A", lt1: "FFFFFF", dk2: "005700", lt2: "EEF4EC",
    accent1: "005700", accent2: "86E486", accent3: "1F4E9A", accent4: "C0601A", accent5: "6B6B6B", accent6: "7A3E9D",
    hlink: "1F4E9A", folHlink: "7A3E9D",
  },
};
const HEX = { green: "005700", mint: "86E486", tint: "EEF4EC", blue: "1F4E9A", orange: "C0601A", gray: "6B6B6B", text: "2A2A2A", grid: "D9D9D9" };

const pres = new pptxgen();
pres.layout = "LAYOUT_4x3";
pres.title = "Phaseless P452 SAR imaging with diffusion models";
pres.author = "Nicholas Boo-Rivera and Run Xu";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: "FFFFFF" },
  objects: [
    { image: { x: 4.45, y: 0.6, w: 1.1, h: 1.1, path: IMG + "ref1media/image1.png" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.75, y: 2.0, w: 8.5, h: 1.3, fontSize: 30, bold: true, color: C.text2, align: "center", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.75, y: 3.5, w: 8.5, h: 3.0, fontSize: 16, color: C.text1, align: "center", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  slideNumber: { x: 9.08, y: 7.02, w: 0.6, h: 0.25, fontSize: 12, color: C.accent5, align: "right" },
  objects: [
    { image: { x: 0.25, y: 0.25, w: 0.75, h: 0.75, path: IMG + "ref1media/image1.png" } },
    { placeholder: { options: { name: "title", type: "title", x: 1.2, y: 0.32, w: 7.6, h: 0.6, fontSize: 30, bold: true, color: C.text2, align: "center", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "sub", type: "body", x: 1.2, y: 0.95, w: 7.6, h: 0.36, fontSize: 16, italic: true, color: C.accent3, align: "center", valign: "middle", margin: 0 }, text: "" } },
  ],
});

let SEC = ""; let HIDE = false;
function content(title, sub, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC });
  if (HIDE) s.hidden = true;
  s.addText(title, { placeholder: "title" });
  if (sub) s.addText(sub, { placeholder: "sub" });
  if (notes) s.addNotes(notes);
  return s;
}
function takeaway(s, text) {
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 6.5, w: 8.8, h: 0.52, fill: { color: C.accent2 }, line: { type: "none" }, objectName: "Takeaway bar" });
  s.addText(text, { x: 0.6, y: 6.5, w: 8.8, h: 0.52, fontSize: 16, bold: true, color: C.text1, align: "center", valign: "middle", isTextBox: true, objectName: "Takeaway text" });
}
function card(s, x, y, w, h, head, body, opt = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: opt.fill || C.background2 }, line: { color: opt.line || C.background2, width: 1 }, objectName: "Card " + head });
  const runs = [{ text: head, options: { bold: true, color: opt.headColor || C.text2, fontSize: opt.headSize || 15, breakLine: true } }];
  const lines = Array.isArray(body) ? body : [body];
  lines.forEach((t, i) => runs.push({ text: t, options: { fontSize: opt.size || 13, color: C.text1, breakLine: i < lines.length - 1, paraSpaceBefore: i === 0 ? 4 : 2 } }));
  s.addText(runs, { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h - 0.16, valign: "top", margin: 0, isTextBox: true, objectName: "Card text " + head });
}
function bullets(s, items, x, y, w, h, size = 16) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    { x, y, w, h, fontSize: size, color: C.text1, valign: "top", isTextBox: true, objectName: "Bullets" });
}
function caption(s, text, x, y, w, h = 0.3) {
  s.addText(text, { x, y, w, h, fontSize: 11, italic: true, color: C.accent5, align: "center", valign: "top", isTextBox: true, objectName: "Caption" });
}
function img(s, file, x, y, w, ratio, name) {
  s.addImage({ path: IMG + file, x, y, w, h: w / ratio, altText: name, objectName: name });
}
function eq(s, text, x, y, w, h, size = 18) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: "FFFFFF" }, line: { color: C.accent5, width: 1 }, objectName: "Equation box" });
  s.addText(text, { x, y, w, h, fontSize: size, fontFace: "Cambria", color: C.text1, align: "center", valign: "middle", isTextBox: true, objectName: "Equation" });
}
function eqRuns(s, parts, x, y, w, h, size) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: "FFFFFF" }, line: { color: C.accent5, width: 1 }, objectName: "Equation box" });
  s.addText(parts.map(([t, m]) => ({ text: t, options: { subscript: m === "sub", italic: m === "sub" } })), { x, y, w, h, fontSize: size, fontFace: "Cambria", color: C.text1, align: "center", valign: "middle", isTextBox: true, objectName: "Equation" });
}
function eqbox(s, n, text, x, y, w, h, size) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: "FFFFFF" }, line: { color: C.accent5, width: 0.75 }, objectName: "Eq " + n + " box" });
  s.addText(text, { x, y, w: w - 0.35, h, fontSize: size || 16, fontFace: "Cambria", italic: true, color: C.text1, align: "center", valign: "middle", margin: 2, isTextBox: true, objectName: "Eq " + n });
  s.addText("Eq. " + n, { x: x + w - 0.55, y: y + h - 0.22, w: 0.52, h: 0.2, fontSize: 8, color: C.accent5, align: "right", valign: "bottom", margin: 0, isTextBox: true, objectName: "Eq " + n + " tag" });
}
function panel(s, x, y, w, h, head) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { color: C.background2, width: 1 }, objectName: "Panel " + head });
  s.addText(head, { x: x + 0.12, y: y + 0.06, w: w - 0.24, h: 0.32, fontSize: 15, bold: true, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: "Panel head " + head });
}
function ptext(s, text, x, y, w, h, size) {
  const lines = Array.isArray(text) ? text : [text];
  s.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1, paraSpaceAfter: 3 } })), { x, y, w, h, fontSize: size || 13, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "Panel text" });
}
function arrow(s, x, y, w) {
  s.addShape(pres.shapes.RIGHT_ARROW, { x, y, w, h: 0.32, fill: { color: C.text2 }, line: { type: "none" }, objectName: "Arrow" });
}
function box(s, x, y, w, h, head, sub, hi) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: hi ? C.accent2 : C.background2 }, line: { color: C.text2, width: 1 }, objectName: "Flow " + head });
  s.addText([{ text: head, options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } }, { text: sub, options: { fontSize: 11, color: C.text1 } }],
    { x, y, w, h, align: "center", valign: "middle", margin: 3, isTextBox: true, objectName: "Flow text " + head });
}
function stat(s, x, y, w, big, label, color, size) {
  s.addText(big, { x, y, w, h: 0.75, fontSize: size || 40, bold: true, color: color || C.text2, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Stat " + big });
  s.addText(label, { x, y: y + 0.78, w, h: 0.62, fontSize: 13, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: "Stat label" });
}

// =====================================================================
// 1. Title
pres.addSection({ title: "Background" }); SEC = "Background";
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: SEC });
  s.addText("Imaging Surface UXO Without Phase:\nDiffusion Models for the P452 Rail SAR", { placeholder: "title" });
  s.addText([
    { text: "Nicholas Boo-Rivera · Run Xu", options: { bold: true, fontSize: 18, breakLine: true } },
    { text: "Department of Electrical and Computer Engineering", options: { fontSize: 14, breakLine: true } },
    { text: "University of Hawai‘i at Mānoa", options: { fontSize: 14, breakLine: true } },
    { text: " ", options: { fontSize: 10, breakLine: true } },
    { text: "ECE 693B · Generative AI · Final Presentation · December 2026", options: { fontSize: 13, color: C.accent5 } },
  ], { placeholder: "body" });
  s.addNotes("[Nick, ~30 s] Introduce both of us. One line: we tried to make radar images of unexploded ordnance without the part of the radar signal that is hardest to get right, the phase, and let a generative model fill in what is missing.");
}

// 3. SAR needs phase
{
  const s = content("SAR Needs Phase Coherence", "The P452 rail setup used for every scan in this project",
    "[Nick, ~70 s] The P452 is an impulse radar, 4.0 to 4.6 GHz, on a 1.2 m rail about 5 to 6 ft up, looking at a 20 by 20 ft patch where UXO may lie on the surface. It records an echo at 61 stops, 2 cm apart. Equation 1 is back-projection: for every pixel, read each echo at that pixel's distance, rotate it by the phase that distance should have, and add all 61. That only focuses if each distance is right to a fraction of the 7 cm wavelength. Equation 2: a 2 cm position error changes the round trip by 4 cm, about 3.6 radians of phase. Calibration and timing drift do the same, and our field system has no autofocus.");
  img(s, "ref1media/image2.jpeg", 0.6, 1.5, 1.4, 0.59, "P452 radar");
  img(s, "ref1media/image3.jpg", 2.15, 1.5, 1.78, 0.752, "Rail setup");
  img(s, "ref1media/image4.jpg", 4.08, 1.5, 2.48, 1.048, "Example coherent SAR image");
  card(s, 6.75, 1.5, 2.65, 2.37, "One scan", ["61 echoes, 2 cm apart", "1.2 m rail, 5–6 ft high", "4.0–4.6 GHz, λ ≈ 7 cm", "20 × 20 ft scene"], { size: 14 });
  eqbox(s, 1, "I(p) = Σₖ wₖ sₖ(Rₖ(p)) · exp( j4π f꜀ Rₖ(p) / c )", 0.6, 4.15, 5.6, 0.7, 16);
  eqbox(s, 2, "Δφ = 4π Δr / λ ≈ 3.6 rad", 6.35, 4.15, 3.05, 0.7, 14);
  bullets(s, [
    "Back-projection adds the 61 echoes at every pixel; it focuses only if their phases line up",
    "A 2 cm rail error is half a wavelength of round trip; calibration and timing drift do the same",
  ], 0.6, 5.0, 8.8, 1.4, 15);
  takeaway(s, "Sharp images need the phase of every echo right to a few millimetres");
}

// 4. Animation A
{
  const s = content("When Phase Goes Wrong", "Three point targets, imaged one rail stop at a time (animation)",
    "[Nick, ~60 s] Animation: three point targets, P452 geometry, adding one rail stop at a time. Left: exact positions, the rings cancel everywhere except at the targets and you get three sharp points. Middle: the same data with a smooth 2 cm rail error that the processor does not know about: the targets smear. Right: throw the phase away and add only the envelopes: errors no longer matter, but you are left with rings, and three targets become two arcs. That right-hand picture is all you get from magnitudes with ordinary processing. Our question is whether a model can get from the right panel back to the left one.");
  img(s, "deck_bp_buildup.gif", 0.5, 1.55, 9.0, 2.8, "Animation: coherent and envelope back-projection building up over 61 rail stops");
  card(s, 0.6, 4.95, 2.8, 1.35, "Exact phase", "Echoes cancel except at the targets: sharp points", { size: 13 });
  card(s, 3.6, 4.95, 2.8, 1.35, "2 cm rail error", "Phases no longer line up: targets smear", { size: 13 });
  card(s, 6.6, 4.95, 2.8, 1.35, "No phase", "Immune to errors, but only rings remain", { size: 13 });
  takeaway(s, "Envelopes survive position errors but lose where along the rail a target is");
}

// 6. Previous work
{
  const s = content("Previous Work", "Phase retrieval, phaseless SAR, and diffusion models for inverse problems",
    "[Nick, ~80 s] Recovering a signal from the magnitudes of measurements is the classic phase retrieval problem. Wirtinger flow (2015) is the standard non-convex solver. Moscoso et al. (2019) did synthetic aperture imaging from intensity only. Diffusion models (Ho 2020) became priors for inverse problems: DDRM and DPS steer a trained model toward agreement with the measurements, and DOLPH (2022) did this for phase retrieval. Kazemi et al. (2023) did phaseless SAR with learned denoisers, on synthetic data. GeoDiff-SAR (2026) guides a diffusion model with geometry to fill missing SAR views. In our lab: Nick's P452 rail SAR and multi-aspect fusion, and Run's V-MD3 SAR work. The gap: none of these used a conditional diffusion model on a real near-field rail radar, judged by target detection.");
  const ev = [
    ["2015", "Wirtinger flow", "phase retrieval from magnitudes (Candès et al.)"],
    ["2019", "Intensity-only SAR", "imaging without phase (Moscoso et al.)"],
    ["2020", "DDPM", "denoising diffusion models (Ho et al.)"],
    ["2022", "DDRM · DOLPH", "diffusion priors for inverse problems and phase retrieval"],
    ["2023", "DPS · Kazemi et al.", "posterior sampling; learned priors for phaseless SAR"],
    ["2026", "GeoDiff-SAR", "diffusion guided by geometry for missing SAR views"],
    ["Lab", "P452 rail SAR · V-MD3", "Nick: multi-aspect UXO SAR; Run: V-MD3 SAR"],
  ];
  s.addShape(pres.shapes.LINE, { x: 1.55, y: 1.65, w: 0, h: 4.45, line: { color: C.text2, width: 2 }, objectName: "Timeline line" });
  ev.forEach(([yr, h, d], i) => {
    const y = 1.55 + i * 0.64;
    s.addText(yr, { x: 0.5, y, w: 0.9, h: 0.4, fontSize: 14, bold: true, color: i === 6 ? C.accent4 : C.text2, align: "right", valign: "middle", isTextBox: true, objectName: "Year " + yr });
    s.addShape(pres.shapes.OVAL, { x: 1.47, y: y + 0.12, w: 0.16, h: 0.16, fill: { color: i === 6 ? C.accent4 : C.text2 }, line: { type: "none" }, objectName: "Dot " + yr });
    s.addText([{ text: h + "   ", options: { bold: true, color: C.text1 } }, { text: d, options: { color: C.accent5 } }],
      { x: 1.8, y, w: 7.6, h: 0.4, fontSize: 14, valign: "middle", isTextBox: true, objectName: "Event " + h });
  });
  takeaway(s, "Gap: conditional diffusion on a real near-field rail radar, judged by detection");
}

// 6b. Phase retrieval problem (moved: motivates the simulated data)
{
  const s = content("How Phase Retrieval Works", "Recover a scene from the magnitudes of its measurements",
    "[Nick, ~80 s] Phase retrieval, equation 3: we measure y, the magnitude of A x plus noise, where x is the scene and A is the radar. The magnitude throws the phase away, so many different scenes give the same y. Our first prototype showed this: fitting the magnitudes almost perfectly with no prior still returned the wrong scene. So the prior, knowledge of what real scenes look like, does the real work, which makes this a generative-modelling problem. Equations 4 to 6 show how much is lost. A range cell is 25 cm. With phase, the 1.2 m rail resolves about 10 cm side to side. Without phase, side-to-side position only shows up as a small shift in range along the rail, less than one range cell, so the resolution is about 70 cm: seven times coarser. The model has to fill that in, and what it fills in with comes from the scenes it learned from. That is why the next part is all about how we made those scenes.");
  eqbox(s, 3, "y = | A x | + e", 0.6, 1.6, 4.2, 0.8, 24);
  caption(s, "y: 61 strength profiles · x: scene image · A: radar · e: noise", 0.6, 2.45, 4.2);
  bullets(s, [
    "Many scenes x give the same y: the problem is ill-posed",
    "Prototype: fitting y to 0.01% with no prior still gave the wrong scene",
    "The model learns what realistic scenes look like from simulated scenes, and picks a plausible one",
  ], 0.6, 3.0, 4.3, 3.2, 15);
  panel(s, 5.15, 1.6, 4.25, 4.65, "What phase was worth");
  ptext(s, "Range cell", 5.3, 2.05, 4.0, 0.3, 13);
  eqbox(s, 4, "δᵣ = c / 2B ≈ 25 cm", 5.3, 2.35, 3.95, 0.55, 15);
  ptext(s, "Side to side, with phase", 5.3, 3.0, 4.0, 0.3, 13);
  eqbox(s, 5, "δₓ ≈ λρ / 2L ≈ 10 cm", 5.3, 3.3, 3.95, 0.55, 15);
  ptext(s, "Side to side, strengths only", 5.3, 3.95, 4.0, 0.3, 13);
  eqbox(s, 6, "ΔR ≈ Lx / ρ  →  δₓ ≈ ρ δᵣ / L ≈ 70 cm", 5.3, 4.25, 3.95, 0.55, 14);
  ptext(s, "7× coarser: the model must fill in side-to-side detail", 5.3, 5.0, 4.0, 0.8, 13);
  takeaway(s, "No unique answer without phase, so the model needs a learned prior");
}

// =====================================================================
pres.addSection({ title: "Training data" }); SEC = "Training data";
// 7. Simulation pipeline
{
  const s = content("How the Training Samples Are Made", "MATLAB: a random scene, then the same images our processor makes",
    "[Nick, ~70 s] Real scans with known answers are scarce, so every training pair comes from MATLAB. Step 1 draws a random scene: a 64 by 64 complex reflectivity map of the 20 by 20 ft patch, with clutter and up to four UXO. Step 2 simulates the raw P452 scan: 61 rail positions by 1344 samples, with the measured pulse shape, antenna beam, 1/R² spreading, noise and rail errors. Step 3 is a MATLAB port of our real processor, so simulated and real data go through the same code. For every scene we save five things: the clean coherent image, which is what the model should produce; the coherent image with rail errors; the envelope image; the envelope stack, which is the model's input; and an image of the targets alone, which tells us how much each target stands out from clutter.");
  const fl = [["1. Scene", "64 × 64 reflectivity: soil, clutter, 0–4 UXO"], ["2. Raw scan", "61 positions × 1344 samples, pulse, beam, noise, rail errors"], ["3. Processor", "MATLAB port of the real P452 chain"], ["4. Saved", "5 images per scene (below)"]];
  fl.forEach(([h, d], i) => { box(s, 0.45 + i * 2.4, 1.7, 1.95, 1.25, h, d, i === 3); if (i < 3) arrow(s, 2.43 + i * 2.4, 2.17, 0.4); });
  const saved = [
    ["Coherent BP", "error-free phase: the model's target"],
    ["Coherent BP + errors", "what a rail without autofocus gives (BPj)"],
    ["Envelope BP", "strengths only, summed (ENVj)"],
    ["Envelope stack", "all 61 strength profiles: the model's input"],
    ["Targets only", "no clutter: how much each target stands out (SCR)"],
  ];
  s.addTable([
    [{ text: "Saved per scene", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }, { text: "What it is for", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }],
    ...saved.map(([a, b]) => [{ text: a, options: { bold: true, color: HEX.green } }, b]),
  ], { x: 1.0, y: 3.3, w: 8.0, colW: [2.6, 5.4], fontSize: 14, color: HEX.text, border: { type: "solid", pt: 0.5, color: "BFBFBF" }, rowH: 0.42, valign: "middle", objectName: "Saved table" });
  takeaway(s, "Simulated and real scans go through the same processing code");
}

// 8. Parameters
{
  const s = content("What Changes From Scene to Scene", "Each scene draws its own values; ranges from the MATLAB generator",
    "[Nick, ~80 s] This is what the model sees variety in. Ground: soil moisture and roughness feed the Oh soil model at each pixel's angle, plus slopes, bumps and speckle texture, and an overall clutter gain. Clutter objects: rocks, metal fragments, vegetation, and trees in 40% of scenes. Targets: 0 to 4 UXO, 15% of scenes empty, from seven types, from a 40 mm grenade to a 155 mm projectile plus our lab's steel pipe surrogate, with random orientation, tilt, size, corrosion, and sometimes a support. Radar: height, antenna beamwidths, noise level, and rail errors up to 1 cm along and 2 cm in range and height. Clutter gain was the one we had to change between versions.");
  card(s, 0.5, 1.55, 4.4, 2.3, "Ground", ["Soil moisture 0.05–0.35, roughness 3–30 mm (Oh soil model)", "Slope up to 5°, bumps up to 10 cm, speckle texture", "Clutter gain −15 to +8 dB"], { size: 15 });
  card(s, 5.1, 1.55, 4.4, 2.3, "Clutter objects", ["0–10 rocks (2–15 cm), 0–5 metal fragments", "0–3 vegetation patches", "Trees in 40% of scenes"], { size: 15 });
  card(s, 0.5, 4.0, 4.4, 2.3, "UXO (0–4 per scene, 15% empty)", ["7 types: 40 mm grenade, 60/81 mm mortar, 105/155 mm projectile, 2.75 in rocket, 4.5 in steel pipe", "Random yaw, tilt (30% up to 15°), size ±15%, corrosion"], { size: 15 });
  card(s, 5.1, 4.0, 4.4, 2.3, "Radar and rail", ["Height 5.0–5.5 ft, beam 30–45° × 60–80°", "Noise: SNR 8–30 dB", "Rail errors up to 1 cm along, 2 cm range and height"], { size: 15 });
  takeaway(s, "About 30 random draws per scene: no two scenes are alike");
}

// 10. Versions and inputs
{
  const s = content("Dataset Versions and Model Inputs", "Three versions: too cluttered, fixed, then two directions",
    "[Nick, ~70 s] Three versions of the data. In version 1, clutter was so strong that most targets were hidden even in the perfect image, so nothing could be learned about them. Version 2 lowered the clutter to a median target-to-clutter ratio of 5 dB and added the envelope stack and the targets-only image: 19,500 training, 500 validation and 1,000 test scenes. That is the data behind every main result. Version 3 images every scene from a second rail at right angles, for the two-direction experiment. On the right are the three inputs we compared. Only the envelope stack is both phaseless and keeps where along the rail a target is.");
  card(s, 0.5, 1.55, 4.3, 1.35, "v1: heavy clutter", ["Most targets hidden, even in the perfect image"], { size: 13 });
  card(s, 0.5, 3.0, 4.3, 1.55, "v2: main set (21,000 scenes)", ["Clutter lowered (median SCR 5 dB)", "Added envelope stack and targets-only image", "19,500 train · 500 val · 1,000 test"], { size: 13 });
  card(s, 0.5, 4.65, 4.3, 1.6, "v3: two directions (21,000)", ["Second rail at 90°, own errors and noise", "Fresh speckle; target strength depends on view"], { size: 13 });
  s.addTable([
    [{ text: "Input", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }, { text: "Phase?", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }, { text: "What it keeps", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }],
    [{ text: "BPj", options: { bold: true } }, "yes", "Phase, at the wrong positions"],
    [{ text: "ENVj", options: { bold: true } }, "no", "Range only: one summed image"],
    [{ text: "ENVSj", options: { bold: true, color: HEX.green } }, { text: "no", options: { bold: true, color: HEX.green } }, { text: "All 61 profiles: range + rail agreement", options: { bold: true, color: HEX.green } }],
    [{ text: "BP", options: { bold: true } }, "–", "Target: error-free coherent image"],
  ], { x: 5.0, y: 1.55, w: 4.5, colW: [0.9, 0.8, 2.8], fontSize: 13, color: HEX.text, border: { type: "solid", pt: 0.5, color: "BFBFBF" }, rowH: 0.55, valign: "middle", objectName: "Inputs table" });
  caption(s, "BPj, ENVj, ENVSj: the three inputs compared", 5.0, 4.45, 4.5);
  takeaway(s, "Main input: the envelope stack (ENVSj), phaseless but keeps rail agreement");
}

// =====================================================================
pres.addSection({ title: "The model" }); SEC = "The model";
// 12. Envelope stack
{
  const s = content("The Delay-Aligned Envelope Stack", "Turning 61 strength profiles into something a U-Net can use",
    "[Nick, ~70 s] The network works on the image grid, but the measurements live in rail position and range. So for every pixel and every rail stop k, we compute the distance R_k (equation 7) and read stop k's envelope E_k at that distance (equation 8). That gives a stack of 61 images, one per rail stop. Add them up and you get exactly the envelope image: the correlation is 0.9999. Kept apart, they show whether the rail stops agree that something is at that pixel. That agreement is the only side-to-side clue magnitudes carry, and it is what made the phaseless model work. It is one gather on the GPU per batch, with no new data files.");
  eqbox(s, 7, "Rₖ(x, y) = √( (x − uₖ)² + y² + h² )", 0.6, 1.6, 5.0, 0.75, 18);
  eqbox(s, 8, "Yₖ(x, y) = Eₖ( Rₖ(x, y) )", 0.6, 2.5, 5.0, 0.75, 18);
  bullets(s, [
    "61 × 64 × 64 tensor: channel k is rail stop k's view",
    "Summed over k it equals the envelope image (correlation 0.9999)",
    "Kept apart it shows whether the stops agree, which locates a target along the rail",
  ], 0.6, 3.5, 5.1, 2.8, 15);
  stat(s, 6.1, 1.7, 3.3, "0.24 → 0.30", "detection with the summed image vs. the stack (same diffusion model)");
  stat(s, 6.1, 3.9, 3.3, "61", "channels into the U-Net, plus the noisy image");
  takeaway(s, "Keeping the 61 views apart is what made strength-only imaging work");
}

// 13. Models math
{
  const s = content("The Models: Regression vs. Diffusion", "Same U-Net (18.5 M parameters), two ways to train it",
    "[Nick, ~2 min] Both models use the same U-Net: widths 64 to 256, attention at the two smallest scales, about 18.5 million parameters. Regression (equation 9) is trained to minimise squared error to the true image. That gives the average of all scenes consistent with the data, in one pass. It is blurry where the data is uncertain. The diffusion model learns the whole distribution. Training: take a true image, add a known amount of noise (equation 10), and train the network to predict that noise, given the envelope stack (equation 11). Sampling: start from pure noise and remove it in 50 steps, guided by the stack. Each run gives one plausible image; 32 runs give 32 different plausible images. Their average (equation 12) estimates the same posterior mean regression learns, and how many samples agree on a target gives a confidence for each detection.");
  panel(s, 0.5, 1.55, 4.3, 3.35, "Regression");
  eqbox(s, 9, "min E‖ f(Y) − x ‖²  ⇒  f(Y) ≈ E[x | y]", 0.62, 2.0, 4.06, 0.62, 14);
  ptext(s, ["Learns the average of all scenes that fit the data", "One network pass per image", "Blurs whatever the data cannot decide"], 0.65, 2.8, 4.0, 2.0, 15);
  panel(s, 5.0, 1.55, 4.5, 3.35, "Conditional diffusion (DDPM)");
  eqbox(s, 10, "xₜ = √ᾱₜ · x + √(1 − ᾱₜ) · ε", 5.12, 2.0, 4.26, 0.55, 14);
  eqbox(s, 11, "min E‖ ε − ε_θ(xₜ, t, Y) ‖²", 5.12, 2.65, 4.26, 0.55, 14);
  eqbox(s, 12, "x̄ = (1/K) Σᵢ x⁽ⁱ⁾ ≈ E[x | y],  K = 32", 5.12, 3.3, 4.26, 0.55, 14);
  ptext(s, ["T = 1000, linear schedule, 50k steps; DDIM, 50 steps", "Samples that agree on a target = confidence"], 5.15, 3.98, 4.2, 0.9, 13);
  const un = [["Input", "noisy image + 61-channel stack"], ["U-Net", "widths 64·(1, 2, 2, 4), 2 res-blocks per level"], ["Attention", "at 16 × 16 and 8 × 8"], ["Output", "predicted noise ε"]];
  un.forEach(([h, d], i) => { box(s, 0.5 + i * 2.35, 5.1, 2.0, 1.15, h, d, i === 1); if (i < 3) arrow(s, 2.52 + i * 2.35, 5.52, 0.3); });
  takeaway(s, "Diffusion gives many plausible images, so we can see where it is unsure");
}

// 14. Animation C
{
  const s = content("Diffusion Sampling on a Real Scan", "50 denoising steps, guided only by the strength stack (animation)",
    "[Nick, ~50 s] This is the real model running on a real scan from November 8. Left is the noisy image at each step. Middle is the model's current guess of the clean image. Right is the coherent image with phase, which the model never sees; it is only there for comparison. The bright spot appears at about 11 ft, where the coherent image has a target. Different starting noise gives a slightly different picture; we average 32 of them.");
  img(s, "deck_diffusion_denoise.gif", 0.5, 1.6, 9.0, 2.8, "Animation: diffusion model denoising a real Nov 8 scan over 50 steps");
  card(s, 0.6, 5.0, 2.8, 1.3, "Noisy image", "Starts as pure noise", { size: 13 });
  card(s, 3.6, 5.0, 2.8, 1.3, "Current guess", "Steered by the 61 strength profiles", { size: 13 });
  card(s, 6.6, 5.0, 2.8, 1.3, "Coherent BP", "Uses phase; reference only", { size: 13 });
  takeaway(s, "Noise to image in 50 steps: 23 ms on an A100, 3.4 s on a laptop CPU");
}

// =====================================================================
pres.addSection({ title: "Iterations" }); SEC = "Iterations";
// 16. Iterations and downfalls
{
  const s = content("Iterations and Their Downfalls", "Eight attempts, in the order we made them",
    "[Nick, ~2.5 min] How we got here, and what each step taught us. One: a DPS prototype at 32 by 32, a model trained only on clean scenes and nudged toward the measured strengths through the radar equation at every step. It beat envelope imaging but never fully matched the data, and an analytic radar model misses real hardware effects, so we switched to a conditional model trained on simulation. Two: version 1 data, where clutter hid most targets, so we remade it. Three: image inputs. The summed envelope image only reached 0.24, and the coherent image with errors still needs phase. Four: the envelope stack, 0.30 to 0.32, our best phaseless result. Five: training and sampling recipes from the literature. v-prediction with a cosine schedule changes what the network predicts. Classifier-free guidance pushes samples harder toward the data, and on real scans it also strengthened clutter. Residual diffusion only corrects the regression output. The InDI bridge starts from the corrupted coherent image instead of noise. Re-ranking keeps the samples whose strengths best match the measurement. All stayed within chance of 0.32. Six: training on a clutter-free target made it worse, 0.25, because from strengths alone a UXO looks like a rock. Seven: real scans; the first November 8 run put targets 2 ft too far until we fixed the calibration. Eight: two look directions, which did not help yet. The pattern: the input mattered, the recipe did not. Run will now show how we scored everything and what the results were.");
  const it = [
    ["1", "DPS prototype (32×32)", "Prior steered by the radar equation; never fully matched the data"],
    ["2", "v1 data", "Clutter hid most targets, even in the perfect image; remade as v2"],
    ["3", "Image inputs (BPj, ENVj)", "Summed envelope image too weak (0.24); BPj still needs phase"],
    ["4", "Envelope stack (ENVSj)", "Best phaseless result: 0.30–0.32, matching coherent with errors"],
    ["5", "Recipe variants", "v-prediction, guidance, residual, InDI bridge, re-ranking: all within chance"],
    ["6", "Clutter-free target", "Worse (0.25): without phase a UXO looks like a rock"],
    ["7", "Real scans, Nov 8", "Calibration put targets 2 ft too far; fixed, then 4 of 4 found"],
    ["8", "Two directions (v3)", "Joint model no better; trained on one view's image only"],
  ];
  it.forEach(([n, h, d], i) => {
    const y = 1.45 + i * 0.62;
    s.addShape(pres.shapes.OVAL, { x: 0.55, y: y + 0.08, w: 0.42, h: 0.42, fill: { color: i === 3 ? C.accent2 : C.text2 }, line: { type: "none" }, objectName: "Step " + n });
    s.addText(n, { x: 0.55, y: y + 0.08, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: i === 3 ? C.text1 : "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Step num " + n });
    s.addText(h, { x: 1.1, y, w: 2.9, h: 0.58, fontSize: 14, bold: true, color: C.text2, valign: "middle", isTextBox: true, objectName: "Step head " + n });
    s.addText(d, { x: 4.05, y, w: 5.45, h: 0.58, fontSize: 13, color: C.text1, valign: "middle", isTextBox: true, objectName: "Step text " + n });
  });
  takeaway(s, "The input mattered; the training recipe did not");
}

// =====================================================================
pres.addSection({ title: "Results" }); SEC = "Results";
// 17a. How we score
{
  const s = content("How We Score Every Method", "One detector, equal false alarms, and a fixed rule for real scans",
    "[Run, ~70 s] Before the numbers, how we score. Finding UXO is the goal, so every image goes through the same automatic target finder: a heatmap detector trained on clean coherent images. Each target's signal-to-clutter ratio comes from the targets-only image (equation 18). Of 965 targets in the 500 validation scenes, only 497 stand clearly above clutter: those are the visible targets; 246 are bright. For every method we pick the threshold that gives the same false-alarm rate, 0.5 per scene (equation 19), because otherwise a method can look better just by guessing more. Real scans were scored blind: the rule was fixed in advance, results were reported by scan time only, then checked against the coherent images.");
  panel(s, 0.5, 1.5, 4.4, 2.3, "Detector");
  ptext(s, ["CenterNet-style heatmap U-Net, focal loss", "Trained on clean coherent images", "The same detector scores every method"], 0.62, 1.92, 4.2, 1.8, 14);
  panel(s, 5.1, 1.5, 4.4, 2.3, "Equal false alarms");
  eqbox(s, 19, "τₘ :  FAₘ(τₘ) = 0.5 per scene", 5.22, 1.95, 4.16, 0.6, 15);
  ptext(s, "Without this, a method looks better just by guessing more", 5.22, 2.7, 4.16, 1.0, 14);
  panel(s, 0.5, 3.95, 4.4, 2.35, "Which targets count");
  eqbox(s, 18, "SCR = 10 log₁₀( P_target / P_clutter )", 0.62, 4.38, 4.16, 0.6, 14);
  ptext(s, ["Visible: SCR > 6 dB (497 of 965)", "Bright: SCR > 15 dB (246)"], 0.65, 5.1, 4.1, 1.1, 14);
  panel(s, 5.1, 3.95, 4.4, 2.35, "Real scans, blind");
  ptext(s, ["Rule fixed in advance: mean of 32 samples, simulation threshold", "Reported by scan time only, then checked against coherent images", "Agreement: how many of 32 samples find the same spot"], 5.22, 4.37, 4.16, 1.85, 13);
  takeaway(s, "Every number that follows is at the same false-alarm rate");
}

// 17. Simulation results (native chart)
{
  const s = content("Simulation: Equal False Alarms", "500 validation scenes, 497 visible targets, 0.5 false alarms per scene",
    "[Run, ~80 s] Main simulation result. Every bar makes the same number of false alarms, one every two scenes. The envelope image with ordinary processing finds 4 of every 100 visible targets. Coherent imaging with uncorrected rail errors finds 30. Our model, from strengths only, finds 32 with the average of 32 samples, 24 from a single sample. The ceiling is the perfect coherent image at 60, and even a targets-only image with no clutter finds only 77, so clutter rather than the radar hides the rest. Adding the error-corrupted coherent image as a second input got 36 in simulation, but as you will see, that did not carry over to real scans.");
  s.addChart(pres.charts.BAR, [{ name: "Visible targets found", labels: ["Envelope BP\n(no phase)", "Model, 1 sample\n(no phase)", "Coherent BP\nwith rail errors", "Model, mean of 32\n(no phase)", "Model + BPj\n(uses phase)", "Coherent BP,\nerror-free"], values: [0.04, 0.24, 0.30, 0.32, 0.36, 0.60] }], {
    x: 0.5, y: 1.45, w: 6.0, h: 4.9, barDir: "bar", chartColors: [HEX.gray, HEX.mint, HEX.gray, HEX.green, HEX.blue, HEX.gray],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.text, dataLabelFormatCode: "0.00",
    catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.text, catAxisOrientation: "maxMin",
    valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: HEX.gray, valAxisLabelFormatCode: "0.0",
    valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
    showTitle: true, title: "Share of visible targets found", titleFontSize: 13, titleFontFace: "+mn-lt", titleColor: HEX.text, objectName: "Simulation bar chart",
  });
  stat(s, 6.7, 1.7, 2.8, "0.04 → 0.32", "same strength-only data, before and after the model", null, 28);
  stat(s, 6.7, 3.4, 2.8, "0.60", "ceiling: perfect coherent image (clutter hides the rest)");
  caption(s, "Bright targets (>15 dB): 0.09 → 0.57", 6.7, 5.2, 2.8);
  takeaway(s, "From strengths alone, the model matches coherent imaging with rail errors");
}

// 18. Run's test set
{
  const s = content("Test Set: Regression vs. Diffusion", "1,000 test scenes, scored once, paired bootstrap (Run)",
    "[Run, ~80 s] On the held-out test set, scored once with paired bootstrap confidence intervals. Top row of images: what each pipeline produces for the same scenes. The headline: phaseless regression on the stack beats regression on the defocused coherent data by 0.046 in detection, with a confidence interval from 0.015 to 0.075, and makes far fewer false alarms at the same threshold, 0.32 against 1.41 per scene, with the fewest invented targets of any reconstruction. Diffusion on the stack matches regression, 0.33 vs 0.32, but only when we average 32 samples. And the surprise on the right: a detector trained directly on the stack reaches 0.38, beating every reconstruct-then-detect pipeline, 0.36, with p = 0.001. For detection alone, the image is not needed; it is for a person to look at. Note this table uses the mean detection rate over a range of false-alarm levels, so the numbers differ a little from the previous slide.");
  img(s, "run_fig_p6.png", 1.0, 1.4, 8.0, 2.315, "Model outputs on three validation scenes (Run)");
  stat(s, 0.5, 4.95, 2.9, "+0.046", "detection, stack vs. BPj regression (CI +0.015 to +0.075)", null, 28);
  stat(s, 3.55, 4.95, 2.9, "0.32 vs 1.41", "false alarms per scene at the BP threshold", null, 28);
  stat(s, 6.6, 4.95, 2.9, "0.38 vs 0.36", "detector on the stack vs. best reconstruct-then-detect (p = 0.001)", null, 28);
  takeaway(s, "No phase, fewer false alarms; for detection alone, skip the image");
}

// 20. Real scans (ours)
{
  const s = content("Real Scans, Run Blind", "15 scans from Nov 8; the rule was fixed before looking",
    "[Run, ~90 s] Real data. Fifteen scans from November 8, processed blind: average 32 samples, report anything above the threshold that gave one false alarm per two scenes in simulation, and count how many of the 32 samples agree. Results were reported by scan time only, and then Nick checked them against the coherent images. The strength-only model found all 4 targets that are clearly visible in the coherent images, all at the right range, and made only 2 weak guesses in the other 11 scans. Agreement separated them: correct hits had 17 to 22 of 32 samples agreeing, doubtful ones 13 or fewer, though we noticed that after seeing the answers. The model that also used phase, best in simulation, did worst here: 1 target and 8 false guesses. Real phase errors are not like the simulated ones, while strengths hold up.");
  img(s, "report_fig1.png", 0.5, 1.45, 5.3, 2.091, "Simulated scene and real Nov 8 scan: coherent, envelope and model images");
  caption(s, "Bottom: real scan. Blue = target in coherent image; red = model's detection (19/32 agree)", 0.5, 4.0, 5.3, 0.5);
  s.addTable([
    [{ text: "Model", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }, { text: "Found (of 4)", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }, { text: "False (11 scans)", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }],
    [{ text: "Strengths only", options: { bold: true, color: HEX.green } }, { text: "4", options: { bold: true, color: HEX.green } }, { text: "2 weak", options: { bold: true, color: HEX.green } }],
    ["v-pred + guidance training", "3", "0"],
    ["With extra guidance", "3", "8"],
    ["Strengths + BPj (phase)", "1", "8"],
    ["Envelope BP", "0", "0"],
  ], { x: 6.0, y: 1.45, w: 3.5, colW: [1.7, 0.85, 0.95], fontSize: 12, color: HEX.text, border: { type: "solid", pt: 0.5, color: "BFBFBF" }, rowH: 0.45, valign: "middle", objectName: "Real scan table" });
  bullets(s, ["All 4 hits within 0.3 ft in range of the coherent target", "Correct hits: 17–22 of 32 samples agree; doubtful: ≤ 13", "The phase-using model, best in simulation, did worst here"], 0.5, 4.55, 9.0, 1.8, 15);
  takeaway(s, "Strength-only found every clear target and stayed almost silent elsewhere");
}

// =====================================================================
pres.addSection({ title: "Future work" }); SEC = "Future work";
// 22c. Limitations and next steps (merged)
{
  const s = content("Limitations and Next Steps", "What the results do not show yet, and what would fix it",
    "[Run, ~70 s] Left: limitations. All quantitative results are simulated, one seed per model; sample spread did not track actual error. Real data: 15 scans from one day, 4 clear targets judged against the coherent image, not surveyed positions. Right: what fixes each. More real scans with surveyed targets. Simulated clutter as busy as real clutter, retrained once. And two look directions: in simulation, combining two true views raises bright-target detection from 0.59 to 0.75, and combining our one-direction model's outputs from 0.38 to 0.48, but a model trained on both views at once reached only 0.35, because it was trained to output only the first view's image. On four real pairs the second view added nothing yet; we traced that to a fixed bright site feature and a likely 0.25 m calibration offset.");
  card(s, 0.5, 1.5, 4.35, 2.85, "Limitations", [
    "All quantitative results from one simulator, one seed per model",
    "15 real scans from one day; 4 clear targets judged against the coherent image",
    "Simulated clutter less busy than real clutter",
    "Sample spread did not track actual error",
  ], { size: 15 });
  card(s, 5.15, 1.5, 4.35, 2.85, "Next steps", [
    "Real scans with surveyed targets: a true detection rate",
    "Match simulated clutter to real clutter and retrain once",
    "Two look directions: train the model to output both views",
  ], { size: 15 });
  s.addText("Two look directions, simulation (bright targets found)", { x: 0.5, y: 4.5, w: 9.0, h: 0.3, fontSize: 13, bold: true, color: C.text2, align: "center", isTextBox: true, objectName: "Two-view header" });
  stat(s, 0.5, 4.85, 2.9, "0.59 → 0.75", "true images: one view vs. two views combined", null, 26);
  stat(s, 3.55, 4.85, 2.9, "0.38 → 0.48", "our model on each view, outputs combined", null, 26);
  stat(s, 6.6, 4.85, 2.9, "0.35", "joint two-view model, trained on one view's image", C.accent4, 26);
  takeaway(s, "Promising, but measured on simulation and a small set of real scans");
}

// 24. Conclusions
{
  const s = content("Conclusions", "What we can say, and what we cannot yet",
    "[Run, ~60 s] Four conclusions. A diffusion model can form useful radar images from strengths alone: from 0.04 to 0.32 in simulation, matching coherent imaging with rail errors, and on real scans it found every clear target while staying nearly silent elsewhere. Strength-only held up better on real data than models that also used phase. And the limit is the information in the data, side-to-side position about seven times coarser without phase, plus clutter; no training recipe got past it. And from Run's test set: if all you want is detection, a detector trained on the measurement beats reconstructing first; the image is for a person to look at.");
  const cs = [
    ["1", "Strength-only imaging works", "0.04 → 0.32 in simulation, matching coherent with rail errors; 4/4 clear real targets, 2 weak guesses"],
    ["2", "It holds up better on real data", "Phase-using models led in simulation but did worst on real scans"],
    ["3", "The data sets the limit, not the recipe", "Phaseless position is ~7× coarser side to side; every variant stayed at ~0.32"],
    ["4", "For detection alone, detect directly", "A detector on the stack beat every reconstruct-then-detect pipeline"],
  ];
  cs.forEach(([n, h, d], i) => {
    const y = 1.5 + i * 1.18;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.17, w: 0.6, h: 0.6, fill: { color: C.text2 }, line: { type: "none" }, objectName: "Conclusion " + n });
    s.addText(n, { x: 0.6, y: y + 0.17, w: 0.6, h: 0.6, fontSize: 20, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Conclusion num " + n });
    s.addText([{ text: h, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } }, { text: d, options: { fontSize: 14, color: C.text1 } }],
      { x: 1.4, y, w: 8.0, h: 0.95, valign: "middle", isTextBox: true, objectName: "Conclusion text " + n });
  });
  takeaway(s, "A generative prior can replace much of what the phase provided");
}

// 25b. References
{
  const s = content("References", null, "[Backup / submission] Full citations are in the report.");
  const refs = [
    "Candès, Li, Soltanolkotabi. Phase retrieval via Wirtinger flow. IEEE Trans. Inf. Theory, 2015.",
    "Moscoso, Novikov, Papanicolaou, Tsogka. Synthetic aperture imaging with intensity-only data. IEEE TCI, 2019.",
    "Kazemi, Yonel, Yazici. Deep denoising prior-based spectral estimation for phaseless SAR. ICASSP, 2023.",
    "Ho, Jain, Abbeel. Denoising diffusion probabilistic models. NeurIPS, 2020.",
    "Song, Meng, Ermon. Denoising diffusion implicit models. ICLR, 2021.",
    "Kawar, Elad, Ermon, Song. Denoising diffusion restoration models. NeurIPS, 2022.",
    "Chung et al. Diffusion posterior sampling for general noisy inverse problems. ICLR, 2023.",
    "Shoushtari, Liu, Kamilov. DOLPH: diffusion models for phase retrieval. arXiv:2211.00529, 2022.",
    "Saharia et al. Palette: image-to-image diffusion models. SIGGRAPH, 2022.",
    "Salimans, Ho. Progressive distillation (v-prediction). ICLR, 2022 · Hang et al. Min-SNR weighting. ICCV, 2023.",
    "Ho, Salimans. Classifier-free diffusion guidance. arXiv:2207.12598, 2022.",
    "Mardani et al. Residual corrective diffusion (CorrDiff). Commun. Earth Environ., 2025.",
    "Delbracio, Milanfar. Inversion by direct iteration (InDI). TMLR, 2023 · Karras et al. EDM. NeurIPS, 2022.",
    "Zhang et al. GeoDiff-SAR: geometric-prior-guided diffusion for SAR image generation. arXiv:2601.03499, 2026.",
    "Oh, Sarabandi, Ulaby. Empirical model for radar scattering from bare soil. IEEE TGRS, 1992.",
    "Zhou, Wang, Krähenbühl. Objects as points (CenterNet). arXiv:1904.07850, 2019.",
  ];
  s.addText(refs.map((t, i) => ({ text: t, options: { breakLine: i < refs.length - 1, paraSpaceAfter: 4 } })),
    { x: 0.6, y: 1.25, w: 8.8, h: 5.6, fontSize: 11.5, color: C.text1, valign: "top", isTextBox: true, objectName: "Reference list" });
}

// 26. Questions
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: SEC });
  s.addText("Thank You · Questions?", { placeholder: "title" });
  s.addText([
    { text: "Nicholas Boo-Rivera · Run Xu", options: { bold: true, fontSize: 18, breakLine: true } },
    { text: "University of Hawai‘i at Mānoa", options: { fontSize: 14, breakLine: true } },
    { text: " ", options: { fontSize: 10, breakLine: true } },
    { text: "Writing, code and figures were assisted by Claude (Anthropic); all numbers come from our own runs.", options: { fontSize: 12, color: C.accent5 } },
  ], { placeholder: "body" });
  s.addNotes("[Both] Thank the audience and take questions.");
}

// =====================================================================
pres.addSection({ title: "Backup" }); SEC = "Backup"; HIDE = true;
// 2. Overview
{
  const s = content("Overview", "Six parts, about 20 minutes", "[Nick, ~40 s] Scope first: our proposal had two thrusts, token pruning in a transformer detector and a diffusion prior for reconstruction. After instructor feedback we focused entirely on the diffusion part, applied to imaging without phase. Roadmap: background first, then the simulated training data, because you need to know what the model learned from before the math makes sense. Then how phase retrieval works and the models we tried, what went wrong along the way, the results, and what is next.");
  const steps = ["Background", "Training data", "The model", "Iterations", "Results", "Future work"];
  steps.forEach((t, i) => {
    s.addShape(pres.shapes.CHEVRON, { x: 0.45 + i * 1.53, y: 1.75, w: 1.55, h: 0.75, fill: { color: i === 0 ? C.accent2 : C.background2 }, line: { color: C.text2, width: 1 }, objectName: "Chevron " + t });
    s.addText(t, { x: 0.7 + i * 1.53, y: 1.75, w: 1.18, h: 0.75, fontSize: 11, margin: 0, bold: true, color: C.text2, align: "center", valign: "middle", isTextBox: true, objectName: "Chevron text " + t });
  });
  const desc = [
    ["Background", "Why SAR needs phase, previous work, and why going without it needs a learned prior"],
    ["Training data", "20,000+ MATLAB scenes: what is in them and what we randomise"],
    ["The model", "The envelope-stack input and the math of the models we tested"],
    ["Iterations", "Seven attempts and what each one taught us"],
    ["Results", "How we score, simulation, the test set, and real scans run blind"],
    ["Future work", "Limitations, next steps and conclusions"],
  ];
  s.addText(desc.map(([h, d], i) => [{ text: h + ": ", options: { bold: true, color: C.text2 } }, { text: d, options: { breakLine: i < desc.length - 1 } }]).flat(),
    { x: 1.0, y: 2.8, w: 8.0, h: 3.4, fontSize: 16, color: C.text1, valign: "top", paraSpaceAfter: 10, isTextBox: true, objectName: "Overview list" });
  takeaway(s, "Scope: the proposal's diffusion thrust, as narrowed by instructor feedback");
}
// 5. Goal
{
  const s = content("Our Goal: Keep Only the Strengths", "Let a generative model fill in what the phase used to give",
    "[Nick, ~50 s] So the idea: keep only the echo strengths, which survive position errors, and train a generative model to produce the image that the phase would have given. It learns from simulated scenes where we know the answer. We judge it the way it would be used: an automatic target finder runs on its output, at a fixed false-alarm rate, so a method cannot look better just by guessing more.");
  const xs = [0.45, 2.35, 4.25, 6.15, 8.05];
  const heads = [["61 echoes", "real or simulated"], ["Strengths only", "phase discarded"], ["Diffusion model", "trained on simulation"], ["Image", "like coherent BP"], ["Target finder", "same for every method"]];
  heads.forEach(([h, sub], i) => { box(s, xs[i], 1.75, 1.5, 1.1, h, sub, i === 2); if (i < 4) arrow(s, xs[i] + 1.52, 2.14, 0.36); });
  card(s, 0.6, 3.3, 2.8, 2.6, "Robust input", ["Strengths do not depend on millimetre positions", "No autofocus needed"], { size: 15 });
  card(s, 3.6, 3.3, 2.8, 2.6, "Learned prior", ["Simulated UXO scenes teach the model what real scenes look like", "It fills in what magnitudes cannot say"], { size: 15 });
  card(s, 6.6, 3.3, 2.8, 2.6, "Fair scoring", ["Detection rate at an equal false-alarm rate (0.5 per scene)", "Real scans scored blind"], { size: 15 });
  takeaway(s, "Question: can a model turn strength-only data into a usable image?");
}
// 9. Animation B (MATLAB)
{
  const s = content("A Few Training Scenes", "MATLAB animation: ten random scenes from the generator",
    "[Nick, ~50 s] This animation comes straight from the MATLAB generator: ten random scenes. Left is the true reflectivity with the UXO circled, middle is the coherent image with phase, right is what strengths alone give. The panel on the right lists that scene's random draws. Notice how much the clutter changes from scene to scene, and that on the envelope image you cannot point to any target.");
  img(s, "scene_montage_c.gif", 0.35, 1.7, 9.3, 3.405, "MATLAB animation of ten random training scenes");
  caption(s, "Red circles: true UXO. Colour: 25 dB span. Each frame lists that scene's random draws.", 0.5, 4.5, 9.0);
  bullets(s, ["Targets are clear with phase (middle) and invisible with strengths alone (right)", "Clutter level, soil and rail errors change every frame"], 0.8, 4.95, 8.4, 1.3, 15);
  takeaway(s, "The model must learn the middle picture from the right one");
}
// 15. Variants
{
  const s = content("Variants We Tested", "Same data and backbone; changes to training or sampling",
    "[Nick, ~80 s] We tried the main recipes from the diffusion literature. v-prediction (equation 13) with a cosine schedule and Min-SNR weighting changes what the network predicts and how steps are weighted. Training with 10% of conditions dropped lets us use classifier-free guidance (equation 14), which pushes samples harder toward the data. Residual diffusion (equation 15) only corrects the regression output. The InDI bridge (equation 16) starts from the corrupted coherent image instead of noise. Before all of this we built a DPS prototype (equation 17): an unconditional prior nudged at every step toward agreement with the measured magnitudes. We also tried EDM Heun sampling and re-ranking samples by how well their predicted strengths match the measurement.");
  const cards = [
    ["v-prediction (+ cosine, Min-SNR)", "Predict a mix of noise and image", 13, "v = √ᾱₜ · ε − √(1 − ᾱₜ) · x"],
    ["Classifier-free guidance", "Push samples toward the data (w = 1–3)", 14, "ε̃ = (1 + w) ε_θ(xₜ, t, Y) − w ε_θ(xₜ, t, ∅)"],
    ["Residual diffusion", "Diffusion only corrects regression", 15, "x = f(Y) + r"],
    ["InDI bridge (BPj input)", "Walk from the corrupted image, not noise", 16, "xₜ₋δ = (δ/t) x̂₀ + (1 − δ/t) xₜ"],
    ["DPS prototype (32 × 32)", "Unconditional prior, steered by the data", 17, "xₜ₋₁ ← xₜ₋₁ − ζ ∇ ‖ y − |A x̂₀(xₜ)| ‖²"],
  ];
  cards.forEach(([h, d, n, e], i) => {
    const x = 0.5 + (i % 2) * 4.55, y = 1.5 + Math.floor(i / 2) * 1.62;
    panel(s, x, y, 4.45, 1.5, h);
    ptext(s, d, x + 0.12, y + 0.4, 4.2, 0.3, 13);
    eqbox(s, n, e, x + 0.12, y + 0.78, 4.21, 0.6, 13);
  });
  panel(s, 5.05, 4.74, 4.45, 1.5, "Sampler and re-ranking");
  ptext(s, ["DDIM η = 0 or 1, 25–100 steps; EDM Heun", "Keep samples whose strengths best match y"], 5.17, 5.15, 4.2, 1.0, 13);
  takeaway(s, "Each variant changes one thing; the data and the U-Net stay the same");
}
// 19. Averaging + guidance (backup)
{
  const s = content("Backup: Why Averaging Samples Matters", "A single sample is a plausible scene, clutter peaks included (Run)",
    "[Run, ~60 s] Left: image quality rises as we average more samples, approaching regression, the dashed line. Right: false alarms drop with more samples for the phaseless inputs. Each sample is a plausible scene, including plausible clutter peaks that the detector counts; averaging keeps what the samples agree on. Guidance buys a little detection, +0.022, but adds 0.36 false alarms per scene: it strengthens whatever the data suggests, clutter included. The InDI bridge on coherent data was the best fast option: +0.083 detection and fewer false alarms in one 10-step sample.");
  img(s, "run_fig_p9.png", 0.5, 1.5, 9.0, 2.559, "Image skill and false alarms vs. number of samples averaged (Run)");
  card(s, 0.5, 5.2, 2.9, 1.15, "Mean of K samples", "≈ E[x | y]: approaches regression", { size: 13 });
  card(s, 3.55, 5.2, 2.9, 1.15, "Guidance (w = 1)", "+0.022 detection, +0.36 false alarms", { size: 13 });
  card(s, 6.6, 5.2, 2.9, 1.15, "InDI bridge on BPj", "+0.083 detection, −0.47 false alarms", { size: 13 });
  takeaway(s, "Diffusion only matches regression once samples are averaged");
  s.hidden = true;
}
// 19b. Run's findings: detect directly, breakdowns
{
  const s = content("Detect Directly on the Measurement", "Test set: a detector trained on the stack beats reconstruct-then-detect (Run)",
    "[Run, ~80 s] A finding we did not expect. If the only goal is detection, train the detector directly on the measurement. A detector trained on the envelope stack reaches 0.38, against 0.36 for the best reconstruct-then-detect pipeline, which is significant on the paired test (p = 0.001). On coherent data with errors, detectors fine-tuned on reconstructions only tie the direct detector: reconstruction adds no information. Where detection comes from: strength-only pipelines find almost only targets above 15 dB, 0.51 against 0.83 for the perfect image; between 10 and 15 dB they find 0.05 against 0.50. The processor's mean removal leaves a ghost line at cross-range zero; regression on coherent data with errors brings it back, the stack does not. The 40 mm grenade is hardest for everything. Guidance buys +0.022 detection at +0.36 false alarms per scene; the InDI bridge on coherent data gives +0.083 detection with fewer false alarms in one 10-step sample.");
  stat(s, 0.5, 1.5, 4.4, "0.38 vs 0.36", "detector trained on the stack vs. best reconstruct-then-detect (p = 0.001)", null, 32);
  stat(s, 5.1, 1.5, 4.4, "+0.022 / +0.083", "detection from guidance (at +0.36 false alarms) / from the InDI bridge on BPj", null, 32);
  card(s, 0.5, 3.15, 2.9, 3.15, "By target strength", ["Strength-only finds almost only > 15 dB targets: 0.51 vs 0.83 (perfect image)", "10–15 dB: 0.05 vs 0.50"], { size: 13 });
  card(s, 3.55, 3.15, 2.9, 3.15, "Centre-line ghost", ["Mean removal leaves a ghost at cross-range 0", "BPj regression restores it (0.17 false alarms per scene); the stack stays at 0.07–0.11"], { size: 13 });
  card(s, 6.6, 3.15, 2.9, 3.15, "By target type", ["40 mm grenade hardest for every pipeline (perfect image 0.44)", "2.75 in rocket easiest without phase (0.41–0.51)"], { size: 13 });
  takeaway(s, "For detection alone, detect on the measurement; reconstruct for a human");
}
// 21. Run's real captures
{
  const s = content("More Real Captures, Every Pipeline", "Same processing chain; white circles are detections (Run)",
    "[Run, ~60 s] Three more real captures through every pipeline. Top two rows: two pipes on buckets, 9 ft away. Bottom: one pipe on the ground at 10 ft, broadside. Every pipeline finds the single pipe, at 12.3 ft, which matches that capture's known 0.6 m range offset. For the two pipes 0.7 m apart, the stack-based pipelines find one of them: 0.7 m is right at the side-to-side resolution we estimated for strength-only data.");
  img(s, "run_fig_p13.png", 0.5, 1.5, 9.0, 2.429, "Real P452 captures through every pipeline (Run)");
  card(s, 0.5, 5.3, 4.4, 1.05, "Single pipe at 10 ft", "Every pipeline detects it, at the capture's known 0.6 m range offset", { size: 13 });
  card(s, 5.1, 5.3, 4.4, 1.05, "Two pipes 0.7 m apart", "Stack pipelines find one: at the ~0.7 m phaseless resolution limit", { size: 13 });
  takeaway(s, "Real results match the resolution limit predicted from the math");
}
// 22. Two-direction
{
  const s = content("Extension: Two Viewing Directions", "Second rail at 90°: promising in simulation, not yet in practice",
    "[Nick, ~70 s] A target that is faint from one side is often strong from the other; in simulation a target's strength differs by up to 20 dB between two views. With the true images, combining two directions raises bright-target detection from 0.59 to 0.75. Running our one-direction model on each pass and combining raises it from 0.38 to 0.48. The model trained on both passes at once reached only 0.35, because it was trained to output only the first view's image, so targets seen only from the side were never rewarded. On four real two-direction pairs from Nov 16, the second view added nothing. Afterwards we found a fixed bright spot in the west-looking scans, also in the empty-scene scan, and a likely 0.25 m calibration offset; subtracting the empty scene raised west-looking hits from 2 to 8 of 12, but with many more false detections.");
  s.addChart(pres.charts.BAR, [{ name: "Bright targets found", labels: ["True image, 1 view", "True images, 2 views", "Model, 1 view", "Model per view, combined", "Joint 2-view model"], values: [0.59, 0.75, 0.38, 0.48, 0.35] }], {
    x: 0.5, y: 1.45, w: 5.4, h: 4.85, barDir: "col", chartColors: [HEX.gray, HEX.gray, HEX.mint, HEX.green, HEX.orange],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.text, dataLabelFormatCode: "0.00",
    catAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.text,
    valAxisMinVal: 0, valAxisMaxVal: 0.9, valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: HEX.gray, valAxisLabelFormatCode: "0.0",
    valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
    showTitle: true, title: "Bright targets found, equal false alarms (simulation)", titleFontSize: 12, titleFontFace: "+mn-lt", titleColor: HEX.text, objectName: "Two-direction chart",
  });
  card(s, 6.1, 1.45, 3.4, 2.3, "Why the joint model failed", ["It was trained to output only the first view's image", "Targets seen only from the side earned no reward"], { size: 13 });
  card(s, 6.1, 3.95, 3.4, 2.35, "Real pairs (Nov 16)", ["Second view added nothing", "Fixed bright site feature; likely 0.25 m calibration offset", "Background subtraction: 2 → 8 of 12, but more false alarms"], { size: 13 });
  takeaway(s, "Two views help in principle; the model must be trained to output both");
}
// 25. Compute
{
  const s = content("Backup: Compute Behind This Project", "Logged training time; evaluation and sampling not included",
    "[Run, ~45 s] For scale: about 37 GPU-hours of logged training. Thirteen diffusion runs on A100s, about 22 hours, each 50k steps in about 75 minutes, with the first two at 100k steps taking over four hours each. Ten regression and detector runs on a laptop RTX 5070 Ti, about 15 hours. On the data side, about 9 CPU-hours of MATLAB for 42,000 simulated scenes. Fill in any runs not logged here, such as the fine-tuned detectors.");
  stat(s, 0.5, 1.6, 2.9, "≈ 37 h", "GPU training time logged (23 runs)");
  stat(s, 3.55, 1.6, 2.9, "≈ 22 h", "13 diffusion runs on A100 GPUs");
  stat(s, 6.6, 1.6, 2.9, "≈ 15 h", "10 regression and detector runs on a laptop RTX 5070 Ti");
  s.addTable([
    [{ text: "Item", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }, { text: "Count", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }, { text: "Time", options: { bold: true, color: "FFFFFF", fill: { color: HEX.green } } }],
    ["Diffusion run, 50k steps (A100)", "11", "~72–76 min each"],
    ["Diffusion run, 100k steps (A100)", "2", "~4.2 h each"],
    ["Two-direction model (A100)", "1", "76 min"],
    ["Regression and detector runs (laptop)", "10", "22 min – 5.5 h"],
    ["MATLAB scenes (v2 + v3)", "~42,000", "~9 CPU-hours"],
  ], { x: 1.0, y: 3.4, w: 8.0, colW: [4.2, 1.4, 2.4], fontSize: 13, color: HEX.text, border: { type: "solid", pt: 0.5, color: "BFBFBF" }, rowH: 0.42, valign: "middle", objectName: "Compute table" });
  takeaway(s, "Each 50k-step diffusion model trains in about 75 minutes on one A100");
  s.hidden = true;
}
(async () => {
  await pres.writeFile({ fileName: "/home/claude/deck/P452_phaseless_SAR_final.pptx" });
  await applyTheme("/home/claude/deck/P452_phaseless_SAR_final.pptx", THEME);
  console.log("written");
})();
