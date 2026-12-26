/**
 * ComfyUI-CameraAdjust — self-contained WebGL 1.0 interactive 3D mesh camera widget.
 * Zero external libraries. Works completely offline inside any ComfyUI installation.
 */

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_TYPE = "InteractiveCameraAdjust";
const YAW_EPS = 10.0;
const PITCH_EPS = 8.0;
const ZOOM_EPS = 8.0;

// ---------------------------------------------------------------------------
// Minimal 4x4 matrix helpers (column-major Float32Array for WebGL)
// ---------------------------------------------------------------------------
function mat4Identity() {
    const m = new Float32Array(16);
    m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
    return m;
}

function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
        const b0 = b[col * 4];
        const b1 = b[col * 4 + 1];
        const b2 = b[col * 4 + 2];
        const b3 = b[col * 4 + 3];
        out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
        out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
        out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
        out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
}

function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    const m = new Float32Array(16);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (far + near) * nf;
    m[11] = -1.0;
    m[14] = 2.0 * far * near * nf;
    return m;
}

function mat4Translate(x, y, z) {
    const m = mat4Identity();
    m[12] = x; m[13] = y; m[14] = z;
    return m;
}

function mat4RotateX(rad) {
    const c = Math.cos(rad), s = Math.sin(rad);
    const m = mat4Identity();
    m[5] = c; m[6] = s;
    m[9] = -s; m[10] = c;
    return m;
}

function mat4RotateY(rad) {
    const c = Math.cos(rad), s = Math.sin(rad);
    const m = mat4Identity();
    m[0] = c; m[2] = -s;
    m[8] = s; m[10] = c;
    return m;
}

// ---------------------------------------------------------------------------
// Prompt builder mirror (matches nodes.py build_camera_prompt)
// ---------------------------------------------------------------------------
function getYawZoneInfo(yawDeg) {
    const a = Math.abs(yawDeg);
    const s = yawDeg > 0 ? "R" : "L";
    if (a >= 155) return { label: "Opposite", isRear: true };
    if (a >= 115) return { label: `Wrap ${s}`, isRear: true };
    if (a >= 70) return { label: `Quarter ${s}`, isRear: false };
    if (a >= 35) return { label: `Angle ${s}`, isRear: false };
    if (a >= 10) return { label: `Slight ${s}`, isRear: false };
    return { label: "Center", isRear: false };
}

function joinClauses(clauses) {
    if (clauses.length === 1) return clauses[0];
    if (clauses.length === 2) return `${clauses[0]} and ${clauses[1]}`;
    return `${clauses.slice(0, -1).join(", ")}, and ${clauses[clauses.length - 1]}`;
}

// scene_prompt camera-conflict cleanup (mirror of nodes.py strip_camera_conflicts)
// ---------------------------------------------------------------------------
const CAMERA_CONFLICT_PATTERNS = [
    String.raw`(?:slightly|somewhat|a\s+bit|very|extremely|dramatic(?:ally)?|strongly)?\s*(?:low|high)[\s-]+angle(?:\s+(?:shot|view|perspective))?(?:\s+(?:looking|shot)\s+(?:up|down)(?:\s+(?:at|on|toward|towards)\s+(?:the\s+)?\w+)?)?`,
    String.raw`(?:bird|bird's|bird\u2019s|birds)[\s-]*eye(?:'s|\u2019s)?[\s-]+(?:view|shot|perspective|angle)(?:\s+(?:looking\s+down|from\s+above))?`,
    String.raw`(?:worm|worm's|worm\u2019s|worms)[\s-]*eye(?:'s|\u2019s)?[\s-]+(?:view|shot|perspective|angle)(?:\s+(?:looking\s+up|from\s+below))?`,
    String.raw`(?:top[\s-]down|overhead|aerial)\s+(?:view|shot|perspective|angle)`,
    String.raw`(?:eye[\s-]level)(?:\s+(?:view|shot|perspective|angle))?`,
    String.raw`dutch[\s-]+(?:angle|tilt)`,
    String.raw`(?:shot|view|seen|photographed|filmed|captured)\s+from\s+(?:below|above|underneath|beneath)`,
    String.raw`from\s+(?:below|above|underneath|beneath)(?=\s*[,.;:]|\s*$|\n)`,
    String.raw`(?:extreme\s+|medium\s+)?close[\s-]?up(?:\s+(?:shot|view))?`,
    String.raw`(?:extreme\s+|medium[\s-])?wide[\s-]+(?:shot|angle\s+shot|establishing\s+shot)`,
    String.raw`(?:medium|long|establishing|full)\s+shot`,
    String.raw`(?:macro|fisheye)\s+(?:shot|view|lens\s+shot)`,
];
const CAMERA_CONFLICT_RE = new RegExp(
    String.raw`(?<![\w-])(?:(?:a|an|the)\s+)?(?:` + CAMERA_CONFLICT_PATTERNS.map((x) => `(?:${x})`).join("|") + String.raw`)(?![\w-])`,
    "gi"
);
const LONG_SCENE_PROMPT_WORDS = 80;
const LARGE_ORBIT_YAW_DEG = 90.0;
const REVERSE_ANGLE_YAW_DEG = 115.0;

const ROTATION_DROP_CLAUSE_RE = /(?:\b(?:eyes?|eyebrows?|eyelashes?|smirk(?:ing)?|smil(?:e|ing)|grin(?:ning)?|expression|cheekbones?|cheeks?|lips?|mouth|nose|jaw(?:line)?|chin|forehead|facial|face|gazing|staring|glancing|looking\s+(?:at|out|over|into|toward|ahead)|foreground|background|midground|16:9|9:16|4:3|front\s+view|straight-on|facing\s+(?:the\s+)?(?:camera|forward)|wide\s+cinematic|shot\s+description)\b)/i;
const SECTION_HEADER_ONLY_RE = /^[A-Za-z][A-Za-z0-9 &/-]{0,30}:\s*$/;
const FACE_TOKEN_RE = /\b(?:eyes?|eyebrows?|eyelashes?|smirk(?:ing)?|smil(?:e|ing)|grin(?:ning)?|cheekbones?|facial|implants?|expression|gazing|staring)\b/i;

function stripFaceClauses(text) {
    const s = String(text || "").trim();
    if (!s) return "";
    return s.split(/[,;]+/).map((p) => p.trim()).filter((p) => p && !FACE_TOKEN_RE.test(p)).join(", ").trim();
}

function sanitizeScenePromptForRotation(scenePrompt, yaw, sceneCard = null, styleSummary = "") {
    const yawAbs = Math.abs(Number(yaw) || 0);
    const base = scenePrompt ? stripCameraConflicts(scenePrompt) : "";
    if (yawAbs < LARGE_ORBIT_YAW_DEG) return base;

    const effStyle = String(styleSummary || "").trim() || cardText(sceneCard, "style_summary", "");
    const source = effStyle || base;
    if (!source) return "";

    const outLines = [];
    for (const rawLine of source.split("\n")) {
        let line = rawLine.trim();
        if (!line) continue;
        line = line.replace(/([.!?])([A-Z][a-z]+(?:\s+[a-zA-Z]+){0,2}:)/g, "$1 $2");
        const headerMatch = line.match(/^([A-Za-z][A-Za-z &/-]{0,28}:)\s*(.*)$/);
        if (headerMatch) {
            line = headerMatch[2].trim();
            if (!line) continue;
        }
        const keptClauses = [];
        for (const rawSent of line.split(/(?<=[.!?])\s+/)) {
            const sent = rawSent.replace(/^[A-Za-z][A-Za-z &/-]{0,28}:\s*/, "").trim();
            const s = sent.replace(/\.+$/, "");
            if (!s) continue;
            for (const clause of s.split(/[,;]+/)) {
                const c = clause.replace(/\s+/g, " ").trim();
                if (!c || SECTION_HEADER_ONLY_RE.test(c)) continue;
                if (ROTATION_DROP_CLAUSE_RE.test(c)) continue;
                keptClauses.push(c);
            }
        }
        if (keptClauses.length > 0) outLines.push(keptClauses.join(", "));
    }
    return outLines.join(". ").replace(/\s{2,}/g, " ").replace(/^[ ,.;:]+|[ ,.;:]+$/g, "");
}

function stripCameraConflicts(scenePrompt) {
    const text = typeof scenePrompt === "string" ? scenePrompt : "";
    if (!text.trim()) return "";
    const outLines = [];
    for (const line of text.split("\n")) {
        CAMERA_CONFLICT_RE.lastIndex = 0;
        let cleaned = line.replace(CAMERA_CONFLICT_RE, "");
        if (cleaned === line) {
            outLines.push(line);
            continue;
        }
        cleaned = cleaned.replace(/[ \t]{2,}/g, " ");
        cleaned = cleaned.replace(/,(?:\s*,)+/g, ",");
        cleaned = cleaned.replace(/\s+,/g, ",");
        cleaned = cleaned.replace(/,\s*([.;:!?])/g, "$1");
        cleaned = cleaned.replace(/([.;:!?])\s*,/g, "$1");
        cleaned = cleaned.replace(/^\s*[,;:]\s*/, "");
        cleaned = cleaned.replace(/\s*[,;]\s*$/, "");
        cleaned = cleaned.replace(/[ \t]{2,}/g, " ").trim();
        if (cleaned || !line.trim()) outLines.push(cleaned);
    }
    return outLines.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

function wordCount(text) {
    const m = String(text || "").match(/\S+/g);
    return m ? m.length : 0;
}

// Scene-aware camera prompt (VLM scene card) -- mirror of nodes.py
// ---------------------------------------------------------------------------
const ORIENTATION_AZIMUTH = {
    facing_camera: 0,
    front_angled_right: -45,
    front_angled_left: 45,
    profile_facing_right: -90,
    profile_facing_left: 90,
    rear_angled_right: -135,
    rear_angled_left: 135,
    facing_away: 180,
};
const ORIENTATION_CYCLE = [
    "facing_camera",
    "front_angled_right",
    "profile_facing_right",
    "rear_angled_right",
    "facing_away",
    "rear_angled_left",
    "profile_facing_left",
    "front_angled_left",
    "relative",
];
const ORIENTATION_SHORT = {
    facing_camera: "Front",
    front_angled_right: "Front \u2192 R",
    front_angled_left: "Front \u2192 L",
    profile_facing_right: "Profile \u2192 R",
    profile_facing_left: "Profile \u2192 L",
    rear_angled_right: "Rear \u2192 R",
    rear_angled_left: "Rear \u2192 L",
    facing_away: "Rear",
    relative: "Relative (No VLM)",
};
const SCENE_AWARE_MIN_YAW_DEG = 10.0;
const TOP_DETAILS_MIN_PITCH_DEG = 25.0;

function wrap180(x) {
    let y = (Number(x) + 180) % 360;
    if (y < 0) y += 360;
    return y - 180;
}

function normalizeOrientation(value) {
    if (value === null || value === undefined) return null;
    let s = String(value).trim().toLowerCase().replace(/-/g, "_").replace(/ /g, "_");
    s = s.replace(/_+/g, "_").replace(/^_+|_+$/g, "");
    if (s === "" || s === "relative" || s === "relative_(no_vlm)" || s === "none" || s === "no_vlm" || s === "off") return "relative";
    if (Object.prototype.hasOwnProperty.call(ORIENTATION_AZIMUTH, s)) return s;
    const aliases = {
        front: "facing_camera",
        front_view: "facing_camera",
        facing_forward: "facing_camera",
        front_right: "front_angled_right",
        front_three_quarter_right: "front_angled_right",
        front_left: "front_angled_left",
        front_three_quarter_left: "front_angled_left",
        side_facing_right: "profile_facing_right",
        profile_right: "profile_facing_right",
        side_facing_left: "profile_facing_left",
        profile_left: "profile_facing_left",
        rear_right: "rear_angled_right",
        rear_three_quarter_right: "rear_angled_right",
        rear_left: "rear_angled_left",
        rear_three_quarter_left: "rear_angled_left",
        rear: "facing_away",
        back: "facing_away",
        from_behind: "facing_away",
    };
    return Object.prototype.hasOwnProperty.call(aliases, s) ? aliases[s] : null;
}

function sceneCardOrientation(sceneCard, draftOrientation) {
    const override = (draftOrientation !== null && draftOrientation !== undefined) ? normalizeOrientation(draftOrientation) : null;
    if (override === "relative") return null;
    if (override !== null) return override;
    if (sceneCard && typeof sceneCard === "object") {
        const o = normalizeOrientation(sceneCard.draft_orientation);
        if (o !== null && o !== "relative") return o;
    }
    return null;
}

const DEDUPE_STOPWORDS = new Set([
    "the", "and", "with", "from", "into", "for", "its", "her", "his", "their",
    "side", "view", "are", "was", "rear", "back", "front", "far", "other",
    "opposite", "both", "showing", "exposing", "visible", "seen",
]);

function contentWords(text) {
    const out = new Set();
    const m = String(text || "").toLowerCase().match(/[a-z0-9]+/g);
    if (!m) return out;
    for (const w of m) {
        if (w.length >= 3 && !DEDUPE_STOPWORDS.has(w)) out.add(w);
    }
    return out;
}

function dedupeClause(baseText, extraText) {
    const extra = String(extraText || "").trim().replace(/[.,;]+$/, "");
    if (!extra) return "";
    const seen = contentWords(baseText);
    const kept = [];
    let droppedAny = false;
    for (const raw of extra.split(/[,;]+/)) {
        const clause = raw.replace(/\s+/g, " ").trim();
        if (!clause) continue;
        const cWords = contentWords(clause);
        if (cWords.size === 0) { droppedAny = true; continue; }
        let overlap = 0;
        for (const w of cWords) {
            if (seen.has(w)) overlap++;
        }
        const ratio = overlap / cWords.size;
        if (ratio >= 0.6 || (overlap >= 2 && ratio >= 0.5)) { droppedAny = true; continue; }
        const cleaned = clause.replace(/^(?:and|plus|with)\s+/i, "").trim();
        if (cleaned) {
            kept.push(cleaned);
            for (const w of cWords) seen.add(w);
        } else {
            droppedAny = true;
        }
    }
    if (!droppedAny) return extra;
    return kept.join(", ");
}

function cardText(sceneCard, key, fallback) {
    if (sceneCard && typeof sceneCard === "object") {
        const v = sceneCard[key];
        if (typeof v === "string" && v.trim()) return v.trim();
    }
    return fallback;
}

function sceneViewPhrase(targetAz, sceneCard) {
    const subject = cardText(sceneCard, "subject", "subject");
    const front = cardText(sceneCard, "front_details", "its front");
    const rear = stripFaceClauses(cardText(sceneCard, "rear_details", "its back side")) || "its back side";
    const side = cardText(sceneCard, "side_details", "its side profile");
    const secondary = cardText(sceneCard, "secondary_objects", "");
    const opposite = stripFaceClauses(cardText(sceneCard, "opposite_side", ""));
    const a = Math.abs(targetAz);
    if (a < 22.5) return { phrase: `straight-on front view of the ${subject}, showing ${front}`, isRear: false };
    if (a < 67.5) {
        const where = targetAz > 0 ? "right" : "left";
        const sideNew = dedupeClause(front, side);
        const details = sideNew ? `${front} and ${sideNew}` : front;
        return { phrase: `front three-quarter view from the ${where} of the ${subject}, showing ${details}`, isRear: false };
    }
    if (a < 112.5) {
        const where = targetAz > 0 ? "right" : "left";
        if (secondary) {
            return { phrase: `full side profile view from the ${where} of both the ${subject} and ${secondary}, showing ${side}`, isRear: false };
        }
        return { phrase: `full side profile view from the ${where} of the ${subject}, showing ${side}`, isRear: false };
    }
    const oppNew = opposite ? dedupeClause(rear, opposite) : "";
    let oppClause = "";
    if (oppNew) oppClause = `, exposing ${oppNew}`;
    else if (secondary && dedupeClause(rear, secondary)) oppClause = `, viewing the far opposite side of the ${secondary}`;
    if (a < 157.5) {
        const where = targetAz > 0 ? "right" : "left";
        return {
            phrase: `rear three-quarter view from behind and to the ${where} of the ${subject}, seen strictly from behind with the face and front completely out of view, showing ${rear}${oppClause}`,
            isRear: true,
        };
    }
    return {
        phrase: `direct rear view from straight behind the ${subject}, seen strictly from behind with the face and front completely out of view, showing ${rear}${oppClause}`,
        isRear: true,
    };
}

function buildCameraPromptPreview(h, v, z, anchorX, anchorY, promptStyle, scenePrompt = "", sceneCard = null, draftOrientation = null, panX = 0, panY = 0) {
    const hc = Math.max(-180, Math.min(180, Number(h) || 0));
    const vc = Math.max(-60, Math.min(60, Number(v) || 0));
    const zc = Math.max(-50, Math.min(50, Number(z) || 0));
    const hAbs = Math.abs(hc);
    const vAbs = Math.abs(vc);
    const zAbs = Math.abs(zc);
    const spOriginal = String(scenePrompt || "").trim();
    const clauses = [];

    const orientation = sceneCardOrientation(sceneCard, draftOrientation);
    const effCard = orientation !== null ? sceneCard : null;
    const subject = cardText(effCard, "subject", "subject");
    const secondary = cardText(effCard, "secondary_objects", "");
    const sceneAware = orientation !== null && hAbs >= SCENE_AWARE_MIN_YAW_DEG;
    let isRearView = false;
    if (sceneAware) {
        const draftAz = ORIENTATION_AZIMUTH[orientation];
        const targetAz = wrap180(draftAz + hc);
        const view = sceneViewPhrase(targetAz, sceneCard);
        isRearView = view.isRear;
        clauses.push(view.phrase);
    }

    const isReverseAngle = hAbs >= REVERSE_ANGLE_YAW_DEG || isRearView;
    const targetPhrase = secondary ? `the ${subject} and ${secondary}` : `the ${subject}`;

    if (sceneAware && isReverseAngle) {
        clauses[0] = `${clauses[0]}, with reversed scene orientation and background perspective`;
    } else if (sceneAware && hAbs >= 65.0 && secondary) {
        clauses.push("rotating the entire scene and supporting objects together");
    }

    if (!sceneAware && hAbs >= YAW_EPS) {
        const side = hc > 0 ? "right" : "left";
        if (hAbs >= 155) {
            clauses.push("move the camera completely around to the opposite side of the entire 3D scene and all supporting objects, viewing from behind with the foreground/background and left/right layout fully reversed");
        } else if (hAbs >= 115) {
            clauses.push(`orbit the camera far around to the ${side} and behind the entire 3D scene and supporting objects, viewing their far opposite side with the face and front out of view and the background perspective reversed`);
        } else if (hAbs >= 70) {
            clauses.push(`orbit the camera a quarter turn to the ${side} around both the main subject and supporting objects`);
        } else if (hAbs >= 35) {
            clauses.push(`move the camera to the ${side} around the scene for a more angled viewpoint`);
        } else {
            clauses.push(`move the camera slightly to the ${side} around the scene`);
        }
    }

    const sp = (spOriginal || (hAbs >= LARGE_ORBIT_YAW_DEG && cardText(effCard, "style_summary", "")))
        ? sanitizeScenePromptForRotation(spOriginal, hc, effCard)
        : "";

    if (vAbs >= PITCH_EPS) {
        if (vc > 0) {
            if (vAbs >= 42) clauses.push("raise to a steep overhead bird's-eye view");
            else if (vAbs >= 22) clauses.push("raise to a high-angle view looking down");
            else clauses.push("raise to a slightly higher angle");
        } else {
            if (vAbs >= 42) clauses.push("drop the camera to a dramatic ground-level worm's-eye view looking up");
            else if (vAbs >= 22) clauses.push("lower the camera to a low-angle viewpoint looking upward");
            else clauses.push("lower the camera to a slightly lower angle looking up");
        }
    }

    if (sceneAware && vc >= TOP_DETAILS_MIN_PITCH_DEG) {
        const top = cardText(sceneCard, "top_details", "");
        if (top) {
            const topNew = dedupeClause(clauses.join(" "), top);
            if (topNew) clauses.push(`showing ${topNew}`);
        }
    }

    if (zAbs >= ZOOM_EPS) {
        if (zc > 0) {
            if (zAbs >= 25) clauses.push("zoom in close for a tight close-up shot");
            else clauses.push("move the camera closer for a tighter medium close-up");
        } else {
            if (zAbs >= 25) clauses.push("pull far back to a wide establishing shot");
            else clauses.push("pull back to a medium-wide shot");
        }
    }

    const px = Math.max(-100, Math.min(100, Number(panX) || 0));
    const py = Math.max(-100, Math.min(100, Number(panY) || 0));
    if (Math.abs(px) >= 12) {
        clauses.push(px > 0
            ? "shift camera right, placing the subject toward the left side of the frame"
            : "shift camera left, placing the subject toward the right side of the frame");
    }
    if (Math.abs(py) >= 12) {
        clauses.push(py > 0
            ? "shift camera upward, framing the subject lower in the frame"
            : "shift camera downward, placing subject higher in the frame");
    }

    if (clauses.length === 0) {
        return spOriginal;
    }

    const joined = joinClauses(clauses);
    const action = joined.charAt(0).toUpperCase() + joined.slice(1);

    let anchorNote = "";
    if (Math.abs(anchorX - 0.5) >= 0.08 || Math.abs(anchorY - 0.5) >= 0.08) {
        const hPos = anchorX < 0.42 ? "left" : (anchorX > 0.58 ? "right" : "center");
        const vPos = anchorY < 0.42 ? "upper" : (anchorY > 0.58 ? "lower" : "middle");
        anchorNote = `, pivoting around ${vPos}-${hPos}`;
    }

    let spOut = sp;
    if (isReverseAngle && sceneAware && spOut && cardText(effCard, "style_summary", "")) {
        spOut = dedupeClause(action, spOut);
    }

    const s = String(promptStyle || "").trim().toLowerCase();
    const isShort = s === "short" || s === "camera" || s === "camera only" || s === "camera only (short)" || s === "short camera only";
    let merged;
    if (isShort) {
        const base = `${action}${anchorNote}`;
        merged = spOut ? `${base}. Preserve: ${spOut}` : base;
    } else if (isReverseAngle) {
        const keep = "Keep the subject's identity, materials, lighting, and style while re-rendering the viewpoint and background.";
        const base = `${action}${anchorNote}. ${keep}`;
        merged = spOut ? `${base} Style details: ${spOut}` : base;
    } else if (hAbs >= LARGE_ORBIT_YAW_DEG) {
        const keep = "Keep the subject's identity, materials, lighting, and style, re-rendering the 3D viewpoint from the new angle.";
        const base = `${action}${anchorNote}. ${keep}`;
        merged = spOut ? `${base} Scene details: ${spOut}` : base;
    } else {
        const keep = "Keep the exact same subject, environment, lighting, colors, and style from the reference image.";
        const base = `${action}${anchorNote}. ${keep}`;
        merged = spOut ? `${base} Scene details: ${spOut}` : base;
    }
    return merged;
}


function compileShader(gl, type, src) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(shader);
        gl.deleteShader(shader);
        throw new Error("WebGL shader error: " + log);
    }
    return shader;
}

function createProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(prog);
        gl.deleteProgram(prog);
        throw new Error("WebGL program link error: " + log);
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return prog;
}

// ---------------------------------------------------------------------------
// 3D Camera Orbit Gizmo Overlay (drawn on separate 2D canvas so capture stays pure)
// ---------------------------------------------------------------------------
function drawOrbitGizmo(canvas, yawDeg, pitchDeg, zoomPct, hasDepth) {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.5;
    const r = Math.min(w, h) * 0.36;

    // Subtle dark pill background
    ctx.save();
    ctx.fillStyle = "rgba(12, 14, 19, 0.72)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, r + 11, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const yaw = (yawDeg * Math.PI) / 180;
    const pitch = (pitchDeg * Math.PI) / 180;

    // Fixed mini-view angle for readability of the gizmo itself
    const project = (px, py, pz) => {
        const tilt = 0.32;
        const y1 = py * Math.cos(tilt) - pz * Math.sin(tilt);
        const z1 = py * Math.sin(tilt) + pz * Math.cos(tilt);
        const scale = 2.6 / (2.6 - z1 * 0.45);
        return { x: cx + px * r * scale, y: cy - y1 * r * scale, z: z1 };
    };

    // Draw equator ring
    ctx.beginPath();
    for (let i = 0; i <= 40; i++) {
        const a = (i / 40) * Math.PI * 2;
        const p = project(Math.sin(a), 0, Math.cos(a));
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
    }
    ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Draw vertical meridian ring
    ctx.beginPath();
    for (let i = 0; i <= 40; i++) {
        const a = (i / 40) * Math.PI * 2;
        const p = project(0, Math.sin(a), Math.cos(a));
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
    }
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.stroke();

    // Draw center anchor point
    const origin = project(0, 0, 0);
    ctx.fillStyle = hasDepth ? "#38bdf8" : "#94a3b8";
    ctx.beginPath();
    ctx.arc(origin.x, origin.y, 3.2, 0, Math.PI * 2);
    ctx.fill();

    // Camera position on orbit sphere (zoom scales radius visually)
    const camRad = 1.0 - zoomPct * 0.0045;
    const camX = Math.sin(yaw) * Math.cos(pitch) * camRad;
    const camY = Math.sin(pitch) * camRad;
    const camZ = Math.cos(yaw) * Math.cos(pitch) * camRad;
    const camP = project(camX, camY, camZ);

    // Line from camera to center anchor
    ctx.beginPath();
    ctx.moveTo(origin.x, origin.y);
    ctx.lineTo(camP.x, camP.y);
    ctx.strokeStyle = "#4f8cff";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Camera eye dot
    ctx.fillStyle = "#f8fafc";
    ctx.strokeStyle = "#4f8cff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(camP.x, camP.y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Axis ticks
    ctx.fillStyle = "rgba(226, 232, 240, 0.72)";
    ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText("L", cx - r - 6, cy + 3);
    ctx.fillText("R", cx + r + 6, cy + 3);
    ctx.fillText("H", cx, cy - r - 4);
    ctx.restore();
}

// ---------------------------------------------------------------------------
// Per-node interactive widget controller
// ---------------------------------------------------------------------------
const NEUTRAL_EPS = 5.0;

const PAN_EPS = 2.0;

function isNeutralCamera(yaw, pitch, zoom, panX = 0, panY = 0) {
    return (
        Math.abs(yaw) < NEUTRAL_EPS
        && Math.abs(pitch) < NEUTRAL_EPS
        && Math.abs(zoom) < NEUTRAL_EPS
        && Math.abs(panX) < PAN_EPS
        && Math.abs(panY) < PAN_EPS
    );
}


const nodeControllers = new Set();

function findControllerByNodeId(nodeId) {
    const target = String(nodeId);
    const numId = Number(nodeId);
    const graphNode = app.graph?.getNodeById?.(Number.isFinite(numId) ? numId : target)
        ?? app.graph?.getNodeById?.(target);
    if (graphNode && graphNode._cameraAdjustCtrl) {
        return graphNode._cameraAdjustCtrl;
    }
    let fallback = null;
    for (const ctrl of nodeControllers) {
        if (String(ctrl.node?.id) === target) {
            if (ctrl.node?.graph && ctrl.node.graph === app.graph) {
                return ctrl;
            }
            fallback = ctrl;
        }
    }
    return fallback;
}

function getPromptStyleFromNode(node, fallbackStyle) {
    const w = node.widgets?.find((x) => x.name === "prompt_style");
    return w ? String(w.value) : (fallbackStyle || "Universal Edit (Preserve Scene)");
}

function getScenePromptFromNode(node, payloadScenePrompt) {
    if (typeof payloadScenePrompt === "string" && payloadScenePrompt.trim().length > 0) {
        return payloadScenePrompt;
    }
    const w = node?.widgets?.find((x) => x.name === "scene_prompt");
    return w && typeof w.value === "string" ? w.value : "";
}



// ---------------------------------------------------------------------------
// Embedded Zero-Dependency WebGL 1.0 Low-Poly Mesh Renderer (untextured clay + Z-buffer depth)
// Strict WebGL 1.0 / Windows ANGLE: attribute/varying only, no #version 300 es.
// OpenCV orbit convention (+x right, +y down, +z forward).
// ---------------------------------------------------------------------------
const MESH_VERTEX_SHADER = `#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

attribute vec3 a_position;
attribute vec3 a_normal;

uniform mat4 u_view;
uniform mat4 u_proj;

varying vec3 v_viewPos;
varying vec3 v_normal;

void main() {
    vec4 vp = u_view * vec4(a_position, 1.0);
    v_viewPos = vp.xyz;
    // View rotation is orthonormal, so transforming the normal by the view rotation is exact.
    v_normal = mat3(u_view[0].xyz, u_view[1].xyz, u_view[2].xyz) * a_normal;
    gl_Position = u_proj * vp;
}
`;

const MESH_FRAGMENT_SHADER = `#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

uniform float u_depthMode;
uniform float u_invZNear;
uniform float u_invZFar;

varying vec3 v_viewPos;
varying vec3 v_normal;

void main() {
    if (u_depthMode > 0.5) {
        // Inverse view-space depth mapped over the mesh's live Z range: near = 1 (white), far = 0 (black).
        float invZ = 1.0 / max(v_viewPos.z, 0.01);
        float d = clamp((invZ - u_invZFar) / max(u_invZNear - u_invZFar, 1e-5), 0.0, 1.0);
        d = 0.04 + 0.96 * d;
        gl_FragColor = vec4(d, d, d, 1.0);
        return;
    }
    // Warm-neutral studio clay shading (view space: +x right, +y down, +z forward; camera at origin).
    vec3 N = normalize(v_normal);
    vec3 V = normalize(-v_viewPos);
    if (dot(N, V) < 0.0) N = -N;
    vec3 keyDir = normalize(vec3(-0.45, -0.75, -0.6));
    vec3 rimDir = normalize(vec3(0.7, -0.2, 0.5));
    float key = max(dot(N, keyDir), 0.0);
    float fill = max(dot(N, normalize(vec3(0.6, 0.1, -0.7))), 0.0);
    float hemi = 0.5 - 0.5 * N.y;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5) * (0.35 + 0.65 * max(dot(N, rimDir), 0.0));
    vec3 H = normalize(keyDir + V);
    float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.22;
    vec3 clay = vec3(0.80, 0.76, 0.70);
    vec3 col = clay * (0.26 + 0.22 * hemi + 0.62 * key + 0.14 * fill);
    col += vec3(0.45, 0.62, 0.95) * rim * 0.55;
    col += vec3(1.0, 0.97, 0.92) * spec;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// ---------------------------------------------------------------------------
// Low-poly mesh camera math (pure functions, shared by clay preview, Z-buffer depth export
// and anchor picking so all three always use the exact same camera).
// OpenCV convention: +x right, +y down, +z forward. Mesh is bbox-centered at (0, 0, 0).
// ---------------------------------------------------------------------------
const MESH_FIT_MARGIN = 1.3;

function meshZoomScale(zoomPct) {
    const z = Number(zoomPct) || 0;
    return z >= 0 ? 1.0 + z / 50.0 : 1.0 / (1.0 - z / 50.0);
}

function computeMeshBounds(positions) {
    const b = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity], center: [0, 0, 0], radius: 0.8, sphereCenter: [0, 0, 0] };
    if (!positions || positions.length < 3) return b;
    for (let i = 0; i < positions.length; i += 3) {
        for (let k = 0; k < 3; k++) {
            const v = positions[i + k];
            if (v < b.min[k]) b.min[k] = v;
            if (v > b.max[k]) b.max[k] = v;
        }
    }
    for (let k = 0; k < 3; k++) b.center[k] = (b.min[k] + b.max[k]) * 0.5;
    // Bounding sphere around the orbit origin (0,0,0): farthest vertex from the origin, so the
    // whole mesh stays inside the sphere for every yaw/pitch.
    let r2 = 0;
    for (let i = 0; i < positions.length; i += 3) {
        r2 = Math.max(r2, positions[i] * positions[i] + positions[i + 1] * positions[i + 1] + positions[i + 2] * positions[i + 2]);
    }
    b.radius = Math.sqrt(r2);
    b.sphereCenter = b.center.slice();
    if (!(b.radius > 1e-6)) b.radius = 0.8;
    return b;
}

function meshLimitingHalfFovTan(fovYDeg, width, height) {
    const tanV = Math.tan((fovYDeg * Math.PI) / 360.0);
    const aspect = Math.max(1e-3, width / Math.max(1, height));
    // Portrait (aspect < 1): horizontal FOV is the limiting one.
    return aspect < 1 ? tanV * aspect : tanV;
}

function meshBaseDistance(radius, fovYDeg, width, height, margin = MESH_FIT_MARGIN) {
    const tanL = meshLimitingHalfFovTan(fovYDeg, width, height);
    const sinL = tanL / Math.sqrt(1 + tanL * tanL);
    // Distance at which the bounding sphere is exactly tangent to the limiting frustum edge, times margin.
    return (Math.max(1e-4, radius) / Math.max(1e-4, sinL)) * margin;
}

function buildMeshOrbitView(yawDeg, pitchDeg, zoomPct, target, baseDist, panX = 0, panY = 0) {
    const t = target || { x: 0, y: 0, z: 0 };
    const tx = Number(t.x) || 0, ty = Number(t.y) || 0, tz = Number(t.z) || 0;
    const yawRad = ((Number(yawDeg) || 0) * Math.PI) / 180.0;
    const pitchRad = ((Number(pitchDeg) || 0) * Math.PI) / 180.0;
    const dist = Math.max(1e-3, baseDist / meshZoomScale(zoomPct));

    const cy = Math.cos(yawRad), sy = Math.sin(yawRad);
    const cp = Math.cos(pitchRad), sp = Math.sin(pitchRad);
    // Same camera basis as buildOpenCVOrbitView: R = R_y(-yaw) * R_x(-pitch)
    const rx = cy, ry = 0.0, rz = sy;                 // camera right
    const dx = sy * sp, dy = cp, dz = -cy * sp;       // camera down
    const fx = -sy * cp, fy = sp, fz = cy * cp;       // camera forward

    // Camera sits 'dist' behind the orbit target along the viewing direction.
    let cx = tx - fx * dist;
    let cyy = ty - fy * dist;
    let cz = tz - fz * dist;

    // Pan shifts the camera (and thus the framing) along camera right / up.
    const panScale = dist * 0.5;
    const pRight = panScale * ((Number(panX) || 0) / 100.0);
    const pUp = panScale * ((Number(panY) || 0) / 100.0);
    cx += rx * pRight - dx * pUp;
    cyy += ry * pRight - dy * pUp;
    cz += rz * pRight - dz * pUp;

    return new Float32Array([
        rx, dx, fx, 0.0,
        ry, dy, fy, 0.0,
        rz, dz, fz, 0.0,
        -(rx * cx + ry * cyy + rz * cz),
        -(dx * cx + dy * cyy + dz * cz),
        -(fx * cx + fy * cyy + fz * cz),
        1.0,
    ]);
}

function meshFocalPx(fovYDeg, width, height) {
    return (0.5 * height) / Math.tan((fovYDeg * Math.PI) / 360.0);
}

function meshProjectPoint(view, p, fovYDeg, width, height) {
    const x = view[0] * p[0] + view[4] * p[1] + view[8] * p[2] + view[12];
    const y = view[1] * p[0] + view[5] * p[1] + view[9] * p[2] + view[13];
    const z = view[2] * p[0] + view[6] * p[1] + view[10] * p[2] + view[14];
    const f = meshFocalPx(fovYDeg, width, height);
    if (z <= 1e-6) return { u: 0.5, v: 0.5, z, visible: false };
    return { u: 0.5 + (f * x / z) / width, v: 0.5 + (f * y / z) / height, z, visible: true };
}

function meshPickRay(view, u, v, fovYDeg, width, height) {
    // Camera position = -R^T * t
    const tx = view[12], ty = view[13], tz = view[14];
    // Column-major view: rotation rows are (view[0], view[4], view[8]), (view[1], view[5], view[9]), (view[2], view[6], view[10]).
    const origin = [
        -(view[0] * tx + view[4] * ty + view[8] * tz),
        -(view[1] * tx + view[5] * ty + view[9] * tz),
        -(view[2] * tx + view[6] * ty + view[10] * tz),
    ];
    const f = meshFocalPx(fovYDeg, width, height);
    const xc = ((u - 0.5) * width) / f;
    const yc = ((v - 0.5) * height) / f;
    // dir_world = R * (xc, yc, 1)
    let dw = [
        view[0] * xc + view[4] * yc + view[8],
        view[1] * xc + view[5] * yc + view[9],
        view[2] * xc + view[6] * yc + view[10],
    ];
    const l = Math.hypot(dw[0], dw[1], dw[2]) || 1;
    dw = [dw[0] / l, dw[1] / l, dw[2] / l];
    return { origin, dir: dw };
}

function meshRaycast(positions, indices, origin, dir) {
    if (!positions || !indices) return null;
    let bestT = Infinity;
    const ox = origin[0], oy = origin[1], oz = origin[2];
    const ddx = dir[0], ddy = dir[1], ddz = dir[2];
    for (let i = 0; i + 2 < indices.length; i += 3) {
        const ia = indices[i] * 3, ib = indices[i + 1] * 3, ic = indices[i + 2] * 3;
        const ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2];
        const e1x = positions[ib] - ax, e1y = positions[ib + 1] - ay, e1z = positions[ib + 2] - az;
        const e2x = positions[ic] - ax, e2y = positions[ic + 1] - ay, e2z = positions[ic + 2] - az;
        const px = ddy * e2z - ddz * e2y, py = ddz * e2x - ddx * e2z, pz = ddx * e2y - ddy * e2x;
        const det = e1x * px + e1y * py + e1z * pz;
        if (Math.abs(det) < 1e-12) continue;
        const inv = 1.0 / det;
        const sx = ox - ax, sy = oy - ay, sz = oz - az;
        const uu = (sx * px + sy * py + sz * pz) * inv;
        if (uu < 0 || uu > 1) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const vv = (ddx * qx + ddy * qy + ddz * qz) * inv;
        if (vv < 0 || uu + vv > 1) continue;
        const tt = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (tt > 1e-6 && tt < bestT) bestT = tt;
    }
    if (!isFinite(bestT)) return null;
    return { x: ox + ddx * bestT, y: oy + ddy * bestT, z: oz + ddz * bestT, t: bestT };
}

function buildOpenCVProj(fx, fy, width, height) {
    const znear = 0.1;
    const zfar = 400.0;
    return new Float32Array([
        (2.0 * fx) / Math.max(width, 1.0), 0.0, 0.0, 0.0,
        0.0, -(2.0 * fy) / Math.max(height, 1.0), 0.0, 0.0,
        0.0, 0.0, zfar / (zfar - znear), 1.0,
        0.0, 0.0, -(zfar * znear) / (zfar - znear), 0.0,
    ]);
}

class LowPolyMeshRenderer {
    constructor(canvas) {
        this.canvas = canvas;
        this.gl = null;
        this.program = null;
        this.uniforms = {};
        this.attribs = {};
        this.posBuf = null;
        this.normBuf = null;
        this.indexBuf = null;
        this.indexType = null;
        this.indexCount = 0;
        this.vertexCount = 0;
        this.positions = null;
        this.ready = false;
        this.supported = true;
        this.srcW = 1024;
        this.srcH = 1024;
        this.fovDeg = 42.0;
        this.indices = null;
        this.bounds = null;
        this.orbitTarget = null; // {x, y, z} anchor on the mesh, or null = mesh center (0,0,0)
        this.lastAspect = 1.0;
    }

    _ensureContext() {
        if (this.gl) return true;
        if (!this.supported) return false;
        const opts = { alpha: false, antialias: true, depth: true, premultipliedAlpha: false, preserveDrawingBuffer: true };
        const gl = this.canvas.getContext("webgl", opts) || this.canvas.getContext("experimental-webgl", opts);
        if (!gl) {
            this.supported = false;
            return false;
        }
        try {
            this.program = createProgram(gl, MESH_VERTEX_SHADER, MESH_FRAGMENT_SHADER);
        } catch (err) {
            console.warn("[CameraAdjust/Mesh] shader compile failed:", err);
            this.supported = false;
            return false;
        }
        this.gl = gl;
        for (const n of ["a_position", "a_normal"]) this.attribs[n] = gl.getAttribLocation(this.program, n);
        for (const n of ["u_view", "u_proj", "u_depthMode", "u_invZNear", "u_invZFar"]) this.uniforms[n] = gl.getUniformLocation(this.program, n);
        this.posBuf = gl.createBuffer();
        this.normBuf = gl.createBuffer();
        this.indexBuf = gl.createBuffer();
        this.uintExt = gl.getExtension("OES_element_index_uint");
        return true;
    }

    setSourceSize(w, h) {
        this.srcW = Math.max(1, Number(w) || 1024);
        this.srcH = Math.max(1, Number(h) || 1024);
    }

    /** Parse a CMSH binary buffer: header <4sIII, positions f32, normals f32, indices u32. */
    static parseCMSH(buffer) {
        if (!buffer || buffer.byteLength < 16) throw new Error("CMSH buffer too small");
        const dv = new DataView(buffer);
        const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
        if (magic !== "CMSH") throw new Error("Bad CMSH magic: " + magic);
        const version = dv.getUint32(4, true);
        if (version !== 1) throw new Error("Unsupported CMSH version " + version);
        const vertexCount = dv.getUint32(8, true);
        const indexCount = dv.getUint32(12, true);
        const need = 16 + vertexCount * 12 * 2 + indexCount * 4;
        if (buffer.byteLength < need) throw new Error("Truncated CMSH buffer");
        // Copy to guarantee 4-byte alignment for typed-array views.
        const copy = buffer.slice(0);
        const positions = new Float32Array(copy, 16, vertexCount * 3);
        const normals = new Float32Array(copy, 16 + vertexCount * 12, vertexCount * 3);
        const indices = new Uint32Array(copy, 16 + vertexCount * 24, indexCount);
        return { vertexCount, indexCount, positions, normals, indices };
    }

    load(buffer) {
        let mesh;
        try {
            mesh = LowPolyMeshRenderer.parseCMSH(buffer);
        } catch (err) {
            console.warn("[CameraAdjust/Mesh] CMSH parse failed:", err);
            return false;
        }
        if (!mesh.vertexCount || !mesh.indexCount) return false;
        if (!this._ensureContext()) return false;
        const gl = this.gl;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.normBuf);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);

        let idx;
        if (mesh.vertexCount <= 65535) {
            idx = new Uint16Array(mesh.indexCount);
            for (let i = 0; i < mesh.indexCount; i++) idx[i] = mesh.indices[i];
            this.indexType = gl.UNSIGNED_SHORT;
        } else if (this.uintExt) {
            idx = mesh.indices;
            this.indexType = gl.UNSIGNED_INT;
        } else {
            // No 32-bit indices: drop triangles that reference vertices beyond 65535.
            const kept = [];
            for (let i = 0; i + 2 < mesh.indexCount; i += 3) {
                const a = mesh.indices[i], b = mesh.indices[i + 1], c = mesh.indices[i + 2];
                if (a < 65535 && b < 65535 && c < 65535) kept.push(a, b, c);
            }
            idx = new Uint16Array(kept);
            this.indexType = gl.UNSIGNED_SHORT;
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
        this.indexCount = idx.length;
        this.vertexCount = mesh.vertexCount;
        this.positions = mesh.positions;
        this.indices = mesh.indices.subarray(0, this.indexCount);
        this.bounds = computeMeshBounds(mesh.positions);
        this.orbitTarget = null;
        this.ready = this.indexCount > 0;
        return this.ready;
    }

    setOrbitTarget(pt) {
        this.orbitTarget = pt ? { x: Number(pt.x) || 0, y: Number(pt.y) || 0, z: Number(pt.z) || 0 } : null;
    }

    getOrbitTarget() {
        return this.orbitTarget || { x: 0, y: 0, z: 0 };
    }

    /** Orbit radius from the current target that encloses the whole mesh. */
    _fitRadius() {
        const b = this.bounds || { center: [0, 0, 0], radius: 0.8 };
        const t = this.getOrbitTarget();
        const dx = b.center[0] - t.x, dy = b.center[1] - t.y, dz = b.center[2] - t.z;
        return b.radius + Math.hypot(dx, dy, dz);
    }

    /** Shared camera for clay preview, depth export and picking. */
    computeCamera(yawDeg, pitchDeg, zoomPct, panX, panY, w, h) {
        const baseDist = meshBaseDistance(this._fitRadius(), this.fovDeg, w, h, MESH_FIT_MARGIN);
        const view = buildMeshOrbitView(yawDeg, pitchDeg, zoomPct, this.getOrbitTarget(), baseDist, panX, panY);
        const f = meshFocalPx(this.fovDeg, w, h);
        const proj = buildOpenCVProj(f, f, w, h);
        return { view, proj, baseDist };
    }

    pick3DPoint(u, v, yawDeg, pitchDeg, zoomPct, panX, panY) {
        if (!this.ready || !this.positions || !this.indices) return null;
        const w = Math.max(1, this.canvas.width || 1);
        const h = Math.max(1, this.canvas.height || 1);
        const { view } = this.computeCamera(yawDeg, pitchDeg, zoomPct, panX, panY, w, h);
        const ray = meshPickRay(view, u, v, this.fovDeg, w, h);
        const hit = meshRaycast(this.positions, this.indices, ray.origin, ray.dir);
        if (hit) return { x: hit.x, y: hit.y, z: hit.z };
        // Fallback: closest point on the ray to the mesh center.
        const c = (this.bounds && this.bounds.center) || [0, 0, 0];
        const t = (c[0] - ray.origin[0]) * ray.dir[0] + (c[1] - ray.origin[1]) * ray.dir[1] + (c[2] - ray.origin[2]) * ray.dir[2];
        return { x: ray.origin[0] + ray.dir[0] * t, y: ray.origin[1] + ray.dir[1] * t, z: ray.origin[2] + ray.dir[2] * t };
    }

    projectOrbitTarget(yawDeg, pitchDeg, zoomPct, panX, panY) {
        const w = Math.max(1, this.canvas.width || 1);
        const h = Math.max(1, this.canvas.height || 1);
        const { view } = this.computeCamera(yawDeg, pitchDeg, zoomPct, panX, panY, w, h);
        const t = this.getOrbitTarget();
        return meshProjectPoint(view, [t.x, t.y, t.z], this.fovDeg, w, h);
    }

    _focal(w, h) {
        // Fit the normalized mesh (max extent 1.6, radius ~0.8) into the draft aspect at zoom 0.
        const fov = (this.fovDeg * Math.PI) / 180.0;
        const aspect = w / Math.max(1, h);
        const halfMin = 0.5 * Math.min(h, w);
        return (halfMin / Math.tan(fov * 0.5)) * (aspect > 0 ? 1.0 : 1.0) * 1.0 / 0.62 * 0.5 * 1.0 + 0.0;
    }

    _depthRange(view) {
        const p = this.positions;
        let zMin = Infinity, zMax = -Infinity;
        if (p) {
            for (let i = 0; i < p.length; i += 3) {
                const z = view[2] * p[i] + view[6] * p[i + 1] + view[10] * p[i + 2] + view[14];
                if (z < zMin) zMin = z;
                if (z > zMax) zMax = z;
            }
        }
        if (!isFinite(zMin) || !isFinite(zMax)) { zMin = 1.0; zMax = 3.0; }
        zMin = Math.max(zMin, 0.05);
        zMax = Math.max(zMax, zMin + 1e-3);
        return { invZNear: 1.0 / zMin, invZFar: 1.0 / zMax };
    }

    render(yawDeg, pitchDeg, zoomPct, panX, panY, outW, outH, depthMode = false) {
        if (!this.ready || !this.gl || !this.program) return;
        const gl = this.gl;
        const w = Math.max(1, Math.floor(outW));
        const h = Math.max(1, Math.floor(outH));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }
        // Orbit around the mesh center (or the picked anchor) at a distance that fits the
        // bounding sphere at zoom = 0 for any yaw/pitch. Same camera for clay + depth.
        const { view, proj } = this.computeCamera(yawDeg, pitchDeg, zoomPct, panX, panY, w, h);

        gl.viewport(0, 0, w, h);
        if (depthMode) {
            gl.clearColor(0.0, 0.0, 0.0, 1.0);
        } else {
            gl.clearColor(0x11 / 255, 0x15 / 255, 0x1e / 255, 1.0);
        }
        gl.disable(gl.BLEND);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        gl.depthMask(true);
        gl.disable(gl.CULL_FACE);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

        gl.useProgram(this.program);
        gl.uniformMatrix4fv(this.uniforms.u_view, false, view);
        gl.uniformMatrix4fv(this.uniforms.u_proj, false, proj);
        gl.uniform1f(this.uniforms.u_depthMode, depthMode ? 1.0 : 0.0);
        if (depthMode) {
            const r = this._depthRange(view);
            gl.uniform1f(this.uniforms.u_invZNear, r.invZNear);
            gl.uniform1f(this.uniforms.u_invZFar, r.invZFar);
        } else {
            gl.uniform1f(this.uniforms.u_invZNear, 1.0);
            gl.uniform1f(this.uniforms.u_invZFar, 0.0);
        }

        gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
        gl.enableVertexAttribArray(this.attribs.a_position);
        gl.vertexAttribPointer(this.attribs.a_position, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.normBuf);
        gl.enableVertexAttribArray(this.attribs.a_normal);
        gl.vertexAttribPointer(this.attribs.a_normal, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuf);
        gl.drawElements(gl.TRIANGLES, this.indexCount, this.indexType, 0);
        gl.disable(gl.DEPTH_TEST);
    }

    _captureSize() {
        const maxSide = 1024;
        const scale = Math.min(1, maxSide / Math.max(this.srcW, this.srcH, 1));
        return [Math.max(64, Math.round(this.srcW * scale)), Math.max(64, Math.round(this.srcH * scale))];
    }

    captureDataUrl(yawDeg, pitchDeg, zoomPct, panX, panY, outW, outH) {
        if (!this.ready || !this.gl) return "";
        if (!outW || !outH) [outW, outH] = this._captureSize();
        const prevW = this.canvas.width, prevH = this.canvas.height;
        this.render(yawDeg, pitchDeg, zoomPct, panX, panY, outW, outH, false);
        let url = "";
        try { url = this.canvas.toDataURL("image/png"); } catch (err) { console.warn("[CameraAdjust/Mesh] capture failed:", err); }
        this.render(yawDeg, pitchDeg, zoomPct, panX, panY, prevW, prevH, false);
        return url;
    }

    captureDepthDataUrl(yawDeg, pitchDeg, zoomPct, panX, panY, outW, outH) {
        if (!this.ready || !this.gl) return "";
        if (!outW || !outH) [outW, outH] = this._captureSize();
        const prevW = this.canvas.width, prevH = this.canvas.height;
        this.render(yawDeg, pitchDeg, zoomPct, panX, panY, outW, outH, true);
        let url = "";
        try {
            // Opaque PNG: RGB = Z-buffer inverse depth (near white, far black), background black.
            url = this.canvas.toDataURL("image/png");
        } catch (err) {
            console.warn("[CameraAdjust/Mesh] depth capture failed:", err);
        }
        this.render(yawDeg, pitchDeg, zoomPct, panX, panY, prevW, prevH, false);
        return url;
    }

    /** Shaded clay render of the mesh at the given camera state, max side maxSize (for the VLM prompt). */
    renderClayDataURL(state, maxSize = 512) {
        if (!this.ready || !this.gl) return "";
        const st = state || {};
        const yaw = Number(st.yaw) || 0;
        const pitch = Number(st.pitch) || 0;
        const zoom = Number(st.zoom) || 0;
        const panX = Number(st.panX) || 0;
        const panY = Number(st.panY) || 0;
        const maxSide = Math.max(64, Number(maxSize) || 512);
        const scale = Math.min(1, maxSide / Math.max(this.srcW, this.srcH, 1));
        const outW = Math.max(64, Math.round(this.srcW * scale));
        const outH = Math.max(64, Math.round(this.srcH * scale));
        const prevW = this.canvas.width, prevH = this.canvas.height;
        this.render(yaw, pitch, zoom, panX, panY, outW, outH, false);
        let url = "";
        try {
            url = this.canvas.toDataURL("image/jpeg", 0.9);
        } catch (err) {
            console.warn("[CameraAdjust/Mesh] clay capture failed:", err);
        }
        this.render(yaw, pitch, zoom, panX, panY, prevW, prevH, false);
        return url;
    }

    disposeResources() {
        this.ready = false;
        this.positions = null;
        this.indices = null;
        this.bounds = null;
        this.orbitTarget = null;
        this.indexCount = 0;
        this.vertexCount = 0;
    }

    dispose() {
        this.disposeResources();
        if (this.gl) {
            const gl = this.gl;
            for (const b of ["posBuf", "normBuf", "indexBuf"]) {
                if (this[b]) { try { gl.deleteBuffer(this[b]); } catch {} this[b] = null; }
            }
            if (this.program) { try { gl.deleteProgram(this.program); } catch {} this.program = null; }
            try { const lose = gl.getExtension("WEBGL_lose_context"); if (lose) lose.loseContext(); } catch {}
            this.gl = null;
        }
    }
}

function createCameraAdjustWidget(node) {
    const styleId = "camera-adjust-styles-v5-mesh";
    if (!document.getElementById(styleId)) {
        const styleEl = document.createElement("style");
        styleEl.id = styleId;
        styleEl.textContent = `
            .ca-root {
                display: flex;
                flex-direction: column;
                gap: 6px;
                padding: 7px;
                margin: 0;
                background: #14171d;
                border: 1px solid #2b303c;
                border-radius: 8px;
                color: #e5e7eb;
                font-family: Inter, system-ui, -apple-system, sans-serif;
                font-size: 11px;
                box-sizing: border-box;
                width: 100%;
                max-width: 100%;
                height: 100%;
                min-height: 0;
                overflow: hidden;
                user-select: none;
            }
            .ca-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 6px;
            }
            .ca-badges {
                display: flex;
                align-items: center;
                gap: 5px;
                flex-wrap: wrap;
            }
            .ca-badge {
                display: inline-flex;
                align-items: center;
                gap: 4px;
                padding: 2px 7px;
                border-radius: 999px;
                font-size: 10px;
                font-weight: 600;
                letter-spacing: 0.02em;
                background: #222631;
                color: #9ca3af;
                border: 1px solid #323846;
            }
            .ca-badge.waiting {
                background: rgba(245, 158, 11, 0.16);
                color: #fbbf24;
                border-color: rgba(245, 158, 11, 0.45);
            }
            .ca-badge.cached {
                background: rgba(34, 197, 94, 0.18);
                color: #4ade80;
                border-color: rgba(34, 197, 94, 0.5);
            }
            .ca-badge.zone {
                background: rgba(99, 102, 241, 0.14);
                color: #c7d2fe;
                border-color: rgba(99, 102, 241, 0.36);
            }
            .ca-badge.zone.rear {
                background: rgba(236, 72, 153, 0.16);
                color: #f9a8d4;
                border-color: rgba(236, 72, 153, 0.45);
            }
            .ca-badge.vlm-pill {
                cursor: pointer;
                background: rgba(168, 85, 247, 0.15);
                color: #d8b4fe;
                border-color: rgba(168, 85, 247, 0.42);
                font-family: inherit;
                line-height: 1.2;
                transition: filter 120ms ease, opacity 120ms ease;
            }
            .ca-badge.vlm-pill:hover { filter: brightness(1.18); }
            .ca-badge.vlm-pill.relative {
                background: rgba(148, 163, 184, 0.12);
                color: #cbd5e1;
                border-color: rgba(148, 163, 184, 0.3);
            }
            .ca-badge.vlm-pill.pending {
                color: #fcd34d;
                border-color: rgba(245, 158, 11, 0.45);
                background: rgba(245, 158, 11, 0.12);
            }
            .ca-hint {
                font-size: 9.5px;
                color: #6b7280;
            }
            .ca-viewport {
                position: relative;
                width: 100%;
                box-sizing: border-box;
                flex: 1 1 300px;
                min-height: 240px;
                background: #0e1015;
                border: 1px solid #262b36;
                border-radius: 6px;
                overflow: hidden;
                cursor: grab;
            }
            .ca-viewport:active { cursor: grabbing; }
            .ca-mesh-canvas {
                position: absolute;
                left: 50%;
                top: 50%;
                transform: translate(-50%, -50%);
                display: none;
                background: #11151e;
                border: 1px solid rgba(148, 163, 184, 0.35);
                box-sizing: border-box;
            }
            .ca-mesh-pill {
                border: 1px solid #f0b46a;
                color: #f6c98a;
            }
            .ca-mesh-pill.pending { border-color: #6b7280; color: #9ca3af; }
            .ca-mesh-pill.error { border-color: #ef4444; color: #fca5a5; }
            .ca-gizmo-canvas {
                position: absolute;
                z-index: 4;
                top: 8px;
                right: 8px;
                width: 78px;
                height: 78px;
                pointer-events: none;
            }
            .ca-mesh-status {
                position: absolute;
                left: 8px;
                bottom: 8px;
                display: none;
                align-items: center;
                gap: 6px;
                padding: 3px 8px;
                border-radius: 999px;
                font-size: 10px;
                font-weight: 600;
                background: rgba(12, 14, 19, 0.82);
                border: 1px solid rgba(240, 180, 106, 0.55);
                color: #f6c98a;
                pointer-events: none;
                z-index: 4;
            }
            .ca-mesh-status.ready { color: #86efac; border-color: rgba(46, 204, 113, 0.5); }
            .ca-mesh-status.error { color: #fca5a5; border-color: rgba(239, 68, 68, 0.5); }
            .ca-spinner {
                width: 9px;
                height: 9px;
                border-radius: 50%;
                border: 1.5px solid rgba(251, 191, 36, 0.35);
                border-top-color: #fbbf24;
                animation: ca-spin 0.8s linear infinite;
            }
            @keyframes ca-spin { to { transform: rotate(360deg); } }
            .ca-controls {
                display: flex;
                align-items: center;
                gap: 6px;
                flex-wrap: wrap;
            }
            .ca-draft-img {
                position: absolute;
                display: none;
                object-fit: contain;
                background: #0b0d12;
                border: 1px solid rgba(148, 163, 184, 0.35);
                box-sizing: border-box;
                pointer-events: none;
            }
            .ca-draft-select {
                border: 1px solid #3b4254;
                border-radius: 999px;
                padding: 1px 6px;
                font-size: 10px;
                font-weight: 600;
                background: #222631;
                color: #c7d2fe;
                max-width: 170px;
                cursor: pointer;
            }
            .ca-draft-select.pending { color: #fbbf24; }
            .ca-chip {
                border: 1px solid #303746;
                border-radius: 999px;
                padding: 3px 9px;
                font-size: 10.5px;
                font-weight: 600;
                cursor: pointer;
                background: #232834;
                color: #e5e7eb;
            }
            .ca-chip:hover:not(:disabled) { filter: brightness(1.14); }
            .ca-chip:disabled { opacity: 0.42; cursor: not-allowed; }
            .ca-chip.render {
                background: #1e3a5f;
                border-color: #4f8cff;
                color: #dbeafe;
                border-radius: 5px;
            }
            .ca-chip.on {
                background: rgba(46, 204, 113, 0.18);
                border-color: rgba(46, 204, 113, 0.55);
                color: #86efac;
            }
            .ca-chip.view {
                margin-left: auto;
            }
            .ca-empty {
                position: absolute;
                inset: 0;
                display: flex;
                align-items: center;
                justify-content: center;
                text-align: center;
                padding: 12px;
                color: #6b7280;
                font-size: 11px;
                pointer-events: none;
            }
            .ca-viewport.picking { cursor: crosshair; }
            .ca-anchor-dot {
                position: absolute;
                z-index: 5;
                width: 12px;
                height: 12px;
                margin: -6px 0 0 -6px;
                border-radius: 50%;
                border: 2px solid rgba(56, 189, 248, 0.95);
                background: rgba(56, 189, 248, 0.25);
                box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.7);
                pointer-events: none;
                display: none;
            }
            .ca-sliders {
                display: flex;
                flex-direction: column;
                gap: 5px;
                background: #1a1e26;
                border: 1px solid #262b36;
                border-radius: 6px;
                padding: 7px 8px;
            }
            .ca-slider-row {
                display: grid;
                grid-template-columns: 92px 1fr 48px;
                align-items: center;
                gap: 8px;
            }
            .ca-slider-row.muted { opacity: 0.45; }
            .ca-slider-label {
                font-size: 10.5px;
                color: #cbd5e1;
                white-space: nowrap;
            }
            .ca-slider {
                width: 100%;
                height: 4px;
                accent-color: #4f8cff;
                cursor: pointer;
                margin: 0;
            }
            .ca-slider-val {
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                font-size: 10.5px;
                color: #93c5fd;
                text-align: right;
            }
            .ca-prompt-box {
                display: block;
                width: 100%;
                max-width: 100%;
                min-width: 0;
                margin: 0;
                box-sizing: border-box;
                background: #111318;
                border: 1px solid #262b36;
                border-radius: 5px;
                padding: 5px 7px;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                font-size: 10px;
                line-height: 1.35;
                color: #d1d5db;
                min-height: 52px;
                max-height: 360px;
                flex: 0 0 auto;
                overflow-y: auto;
                overflow-x: hidden;
                resize: vertical;
                outline: none;
                user-select: text;
            }
            .ca-prompt-box:focus {
                border-color: #4f8cff;
            }
            .ca-prompt-box.edited {
                border-color: rgba(245, 158, 11, 0.65);
            }
            .ca-vlm-prompt-row {
                display: flex;
                align-items: center;
                gap: 8px;
                margin: 0;
                min-width: 0;
                flex: 0 0 auto;
            }
            .ca-btn.vlm-prompt {
                padding: 3px 8px;
                font-size: 10px;
                border-color: rgba(167, 139, 250, 0.55);
                color: #ddd6fe;
                white-space: nowrap;
            }
            .ca-vlm-prompt-status {
                font-size: 10px;
                color: #9ca3af;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            }
            .ca-vlm-prompt-status.busy { color: #c4b5fd; }
            .ca-vlm-prompt-status.ok { color: #6ee7b7; }
            .ca-vlm-prompt-status.err { color: #fca5a5; }
            .ca-prompt-box.vlm {
                border-color: rgba(167, 139, 250, 0.7);
            }
            .ca-actions {
                display: grid;
                grid-template-columns: 1.15fr 1fr 0.72fr;
                gap: 6px;
                flex: 0 0 auto;
                width: 100%;
                box-sizing: border-box;
            }
            .ca-btn {
                border: 1px solid #303746;
                border-radius: 5px;
                padding: 6px 8px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
                background: #232834;
                color: #e5e7eb;
                transition: filter 120ms ease, opacity 120ms ease, background 120ms ease;
            }
            .ca-btn:hover:not(:disabled) { filter: brightness(1.12); }
            .ca-btn:disabled { opacity: 0.42; cursor: not-allowed; }
            .ca-btn.play {
                background: #1f7a4c;
                border-color: #2ecc71;
                color: #ecfdf5;
            }
            .ca-btn.play.active-pulse {
                box-shadow: 0 0 0 2px rgba(46, 204, 113, 0.25);
            }
            .ca-btn.skip {
                background: #2a2f3c;
                border-color: #4b5563;
            }
            .ca-btn.reset {
                background: #20242e;
                border-color: #363d4d;
                color: #cbd5e1;
            }
        `;
        document.head.appendChild(styleEl);
    }

    const root = document.createElement("div");
    root.className = "ca-root";

    // Prevent LiteGraph from hijacking pointer drags / wheel inside the widget
    for (const evtName of ["pointerdown", "mousedown", "contextmenu", "wheel", "dblclick", "keydown", "keyup"]) {
        root.addEventListener(evtName, (e) => {
            e.stopPropagation();
        });
    }

    root.innerHTML = `
        <div class="ca-header">
            <div class="ca-badges">
                <span class="ca-badge" data-role="status">Idle</span>
                <span class="ca-badge ca-mesh-pill" data-role="mesh-pill" title="Low-poly 3D mesh (Hunyuan3D)" style="display:none">3D Mesh</span>
                <span class="ca-badge zone" data-role="zone-badge">Center</span>
                <button class="ca-badge vlm-pill relative" type="button" data-role="vlm-badge" title="Click to cycle subject orientation in Pass 1 draft">VLM: Relative</button>
                <select class="ca-draft-select" data-role="draft-orientation" title="Draft orientation of the main subject (from the local VLM). Change it if the detected view is wrong." style="display:none"></select>
            </div>
            <span class="ca-hint">Drag: orbit · Right-drag: pan · Shift+click: anchor · Scroll: zoom</span>
        </div>
        <div class="ca-viewport" data-role="viewport">
            <img class="ca-draft-img" data-role="draft-img" alt="" draggable="false">
            <canvas class="ca-mesh-canvas" data-role="mesh-gl"></canvas>
            <canvas class="ca-gizmo-canvas" width="96" height="96" data-role="gizmo"></canvas>
            <div class="ca-anchor-dot" data-role="anchor-dot"></div>
            <div class="ca-mesh-status" data-role="mesh-status"></div>
            <div class="ca-empty" data-role="empty">Run workflow to pause &amp; adjust camera angle</div>
        </div>
        <div class="ca-controls" data-role="controls">
            <button class="ca-chip" type="button" data-role="anchor-btn" title="Click to enter Anchor mode, then click the subject to set the 3D orbit pivot (or Shift+Left-Click anytime)">Anchor</button>
        </div>
        <div class="ca-sliders">
            <div class="ca-slider-row">
                <span class="ca-slider-label">Horizontal (Yaw)</span>
                <input class="ca-slider" type="range" min="-180" max="180" step="1" value="0" data-role="yaw">
                <span class="ca-slider-val" data-role="yaw-val">0°</span>
            </div>
            <div class="ca-slider-row">
                <span class="ca-slider-label">Vertical (Pitch)</span>
                <input class="ca-slider" type="range" min="-60" max="60" step="1" value="0" data-role="pitch">
                <span class="ca-slider-val" data-role="pitch-val">0°</span>
            </div>
            <div class="ca-slider-row">
                <span class="ca-slider-label">Zoom</span>
                <input class="ca-slider" type="range" min="-50" max="50" step="1" value="0" data-role="zoom">
                <span class="ca-slider-val" data-role="zoom-val">0%</span>
            </div>
            <div class="ca-slider-row">
                <span class="ca-slider-label">Pan X</span>
                <input class="ca-slider" type="range" min="-100" max="100" step="1" value="0" data-role="pan-x">
                <span class="ca-slider-val" data-role="pan-x-val">0%</span>
            </div>
            <div class="ca-slider-row">
                <span class="ca-slider-label">Pan Y</span>
                <input class="ca-slider" type="range" min="-100" max="100" step="1" value="0" data-role="pan-y">
                <span class="ca-slider-val" data-role="pan-y-val">0%</span>
            </div>
        </div>
        <div class="ca-vlm-prompt-row" data-role="vlm-prompt-row">
            <button class="ca-btn vlm-prompt" type="button" data-role="vlm-prompt-btn" title="Ask the local VLM to write the prompt from the Pass 1 draft and the current rotated 3D view">✨ VLM Prompt</button>
            <span class="ca-vlm-prompt-status" data-role="vlm-prompt-status"></span>
        </div>
        <textarea class="ca-prompt-box" data-role="prompt" rows="3" placeholder="No camera shift (original framing will be kept)."></textarea>
        <div class="ca-actions">
            <button class="ca-btn play" type="button" data-role="play" disabled>▶ Play</button>
            <button class="ca-btn skip" type="button" data-role="skip" disabled>⏭ Skip (Keep Original)</button>
            <button class="ca-btn reset" type="button" data-role="reset">↺ Reset</button>
        </div>
    `;

    const q = (role) => root.querySelector(`[data-role="${role}"]`);
    const statusBadge = q("status");
    const zoneBadge = q("zone-badge");
    const vlmBadge = q("vlm-badge");
    const viewport = q("viewport");
    const meshCanvas = q("mesh-gl");
    const draftImg = q("draft-img");
    const meshPill = q("mesh-pill");
    const gizmoCanvas = q("gizmo");
    const anchorDot = q("anchor-dot");
    const emptyMsg = q("empty");
    const yawInput = q("yaw");
    const pitchInput = q("pitch");
    const zoomInput = q("zoom");
    const yawVal = q("yaw-val");
    const pitchVal = q("pitch-val");
    const zoomVal = q("zoom-val");
    const promptBox = q("prompt");
    let vlmPromptUiReady = false;
    const playBtn = q("play");
    const skipBtn = q("skip");
    const resetBtn = q("reset");
    const meshStatusPill = q("mesh-status");
    const anchorBtn = q("anchor-btn");
    const panXInput = q("pan-x");
    const panYInput = q("pan-y");
    const panXVal = q("pan-x-val");
    const panYVal = q("pan-y-val");
    const draftSelect = q("draft-orientation");

    const state = {
        waiting: false,
        hasImage: false,
        imgW: 512,
        imgH: 512,
        yaw: 0,
        pitch: 0,
        zoom: 0,
        panX: 0,
        panY: 0,
        pickingAnchor: false,
        hasCustomAnchor: false,
        anchorX: 0.5,
        anchorY: 0.5,
        promptStyle: "Universal Edit (Preserve Scene)",
        scenePrompt: "",
        promptManuallyEdited: false,
        submitting: false,
        cached: false, // True after Play/Resume while the 3D mesh stays live for multi-angle Pass 2
        // VLM scene card + manual draft orientation
        sceneCard: null,
        vlmStatus: "off",
        draftOrientation: null, // null = use scene card; "relative" = no VLM; or one of 8 labels
        draftOrientationOverride: null, // Explicit user override from clickable VLM orientation pill
        // Low-poly 3D mesh (Hunyuan3D-2 Turbo)
        meshStatus: "off",
        meshReady: false,
        meshError: "",
        meshMessage: "",
        meshMeta: null,
        meshFetchSeq: 0,
    };

    if (draftSelect) {
        const opts = [["relative", "Draft: Relative (No VLM)"]].concat(
            Object.keys(ORIENTATION_AZIMUTH).map((k) => [k, "Draft: " + ORIENTATION_SHORT[k]])
        );
        for (const [val, label] of opts) {
            const o = document.createElement("option");
            o.value = val;
            o.textContent = label;
            draftSelect.appendChild(o);
        }
    }

    function computeFittedDraftRect(viewW, viewH, imgW, imgH) {
        const aspect = Math.max(0.05, (imgW || 1) / Math.max(1, imgH || 1));
        let w = Math.max(1, viewW);
        let h = w / aspect;
        if (h > viewH) {
            h = Math.max(1, viewH);
            w = h * aspect;
        }
        w = Math.max(64, Math.floor(w));
        h = Math.max(64, Math.floor(h));
        const left = Math.round((viewW - w) * 0.5);
        const top = Math.round((viewH - h) * 0.5);
        return { left, top, width: w, height: h };
    }

    const meshRenderer = new LowPolyMeshRenderer(meshCanvas);

    function usingMeshNow() {
        return Boolean(state.meshReady && meshRenderer.ready);
    }

    function updateMeshChrome() {
        updateMeshStatusPill();
        if (!meshPill) return;
        const st = state.meshStatus;
        if (st === "off" && !state.meshReady) {
            meshPill.style.display = "none";
            return;
        }
        meshPill.style.display = "";
        if (state.meshReady && meshRenderer.ready) {
            meshPill.className = "ca-badge ca-mesh-pill";
            meshPill.textContent = "3D Mesh";
            const m = state.meshMeta || {};
            meshPill.title = `Low-poly 3D mesh (${Math.round(Number(m.mesh_vertex_count || meshRenderer.vertexCount || 0) / 1000)}k verts, ${Math.round(Number(m.mesh_face_count || 0) / 1000)}k faces${m.mesh_checkpoint ? ", " + m.mesh_checkpoint : ""}). Clay viewport + crisp Z-buffer depth.`;
        } else if (st === "error") {
            meshPill.className = "ca-badge ca-mesh-pill error";
            meshPill.textContent = "Mesh failed";
            meshPill.title = state.meshError ? ("Low-poly mesh failed: " + state.meshError) : "Low-poly mesh unavailable.";
        } else {
            meshPill.className = "ca-badge ca-mesh-pill pending";
            meshPill.textContent = st === "downloading" ? "Downloading..." : "Mesh...";
            meshPill.title = st === "downloading" ? (state.meshMessage || "Downloading Hunyuan3D-2 Turbo...") : "Building untextured low-poly 3D mesh with Hunyuan3D-2 Turbo...";
        }
    }

    let meshTimerInterval = null;
    let meshReadyHideTimer = null;
    let meshGenStartedAt = 0;
    let meshReadyShownFor = 0;

    function stopMeshTimer() {
        if (meshTimerInterval !== null) {
            clearInterval(meshTimerInterval);
            meshTimerInterval = null;
        }
    }

    function clearMeshReadyHideTimer() {
        if (meshReadyHideTimer !== null) {
            clearTimeout(meshReadyHideTimer);
            meshReadyHideTimer = null;
        }
    }

    function meshIsGenerating() {
        const st = state.meshStatus;
        return (st === "pending" || st === "loading" || st === "generating") && !state.meshReady;
    }

    function startMeshTimer() {
        if (!meshGenStartedAt) meshGenStartedAt = performance.now();
        if (meshTimerInterval === null) {
            meshTimerInterval = setInterval(() => {
                if (!meshIsGenerating()) {
                    stopMeshTimer();
                    return;
                }
                updateMeshStatusPill();
            }, 200);
        }
    }

    function resetMeshStatusTimers() {
        stopMeshTimer();
        clearMeshReadyHideTimer();
        meshGenStartedAt = 0;
        meshReadyShownFor = 0;
        state.meshReadyNotice = false;
    }

    function meshElapsedSeconds() {
        if (!meshGenStartedAt) return 0;
        return Math.max(0, (performance.now() - meshGenStartedAt) / 1000);
    }

    function updateMeshStatusPill() {
        if (!meshStatusPill) return;
        if (state.meshStatus === "downloading" && !state.meshReady && (state.waiting || state.cached)) {
            stopMeshTimer();
            meshStatusPill.className = "ca-mesh-status";
            const msg = state.meshMessage || "Downloading Hunyuan3D-2 Turbo...";
            meshStatusPill.innerHTML = '<span class="ca-spinner"></span><span></span>';
            meshStatusPill.lastElementChild.textContent = msg;
            meshStatusPill.style.display = "inline-flex";
            return;
        }
        if (meshIsGenerating() && (state.waiting || state.cached)) {
            startMeshTimer();
            meshStatusPill.className = "ca-mesh-status";
            meshStatusPill.innerHTML = '<span class="ca-spinner"></span><span>3D Mesh in progress · ' + meshElapsedSeconds().toFixed(1) + 's</span>';
            meshStatusPill.style.display = "inline-flex";
            return;
        }
        stopMeshTimer();
        if (state.meshStatus === "error" && (state.waiting || state.cached)) {
            meshStatusPill.className = "ca-mesh-status error";
            const err = state.meshError ? String(state.meshError) : "unavailable";
            meshStatusPill.textContent = "3D Mesh failed · " + (err.length > 60 ? err.slice(0, 57) + "..." : err);
            meshStatusPill.title = err;
            meshStatusPill.style.display = "inline-flex";
            return;
        }
        if (state.meshReady && state.meshReadyNotice) {
            const meta = state.meshMeta || {};
            const secs = Number(meta.mesh_elapsed ?? meta.mesh_time_s ?? meshElapsedSeconds()) || 0;
            meshStatusPill.className = "ca-mesh-status ready";
            meshStatusPill.textContent = "3D Mesh ready · " + secs.toFixed(1) + "s";
            meshStatusPill.style.display = "inline-flex";
            if (meshReadyHideTimer === null) {
                meshReadyHideTimer = setTimeout(() => {
                    meshReadyHideTimer = null;
                    state.meshReadyNotice = false;
                    updateMeshStatusPill();
                }, 2500);
            }
            return;
        }
        meshStatusPill.style.display = "none";
    }

    function layoutAndRenderMesh() {
        const viewW = Math.max(120, viewport.clientWidth || viewport.offsetWidth || 240);
        const viewH = Math.max(120, viewport.clientHeight || viewport.offsetHeight || 200);
        const fit = computeFittedDraftRect(viewW, viewH, state.imgW || 1, state.imgH || 1);
        meshCanvas.style.width = fit.width + "px";
        meshCanvas.style.height = fit.height + "px";
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        meshRenderer.setSourceSize(state.imgW || 1024, state.imgH || 1024);
        meshRenderer.render(
            state.yaw, state.pitch, state.zoom, state.panX, state.panY,
            Math.max(64, Math.round(fit.width * dpr)),
            Math.max(64, Math.round(fit.height * dpr)),
            false
        );
        if (state.hasCustomAnchor && meshRenderer.orbitTarget) {
            const p = meshRenderer.projectOrbitTarget(state.yaw, state.pitch, state.zoom, state.panX, state.panY);
            if (p.visible) {
                anchorDot.style.left = (fit.left + p.u * fit.width) + "px";
                anchorDot.style.top = (fit.top + p.v * fit.height) + "px";
                anchorDot.style.display = "block";
            } else {
                anchorDot.style.display = "none";
            }
        } else {
            anchorDot.style.display = "none";
        }
    }

    async function fetchAndLoadMesh(meta) {
        const seq = ++state.meshFetchSeq;
        state.meshMeta = meta || state.meshMeta;
        try {
            const resp = await api.fetchApi(`/camera_adjust/mesh/${encodeURIComponent(String(node.id))}?t=${Date.now()}`);
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const buf = await resp.arrayBuffer();
            if (seq !== state.meshFetchSeq) return;
            if (!state.waiting && !state.cached) return;
            const ok = meshRenderer.load(buf);
            if (!ok) {
                state.meshReady = false;
                state.meshStatus = "error";
                state.meshError = meshRenderer.supported ? "Empty/invalid CMSH buffer" : "WebGL unavailable for mesh";
            } else {
                state.meshReady = true;
                state.meshStatus = "ready";
                state.meshError = "";
                stopMeshTimer();
                state.meshReadyNotice = true;
            }
        } catch (err) {
            if (seq !== state.meshFetchSeq) return;
            state.meshReady = false;
            state.meshStatus = "error";
            state.meshError = String(err && err.message ? err.message : err);
        }
        refreshAll();
    }

    function handleMeshStatus(data) {
        if (!data) return;
        const st = typeof data.mesh_status === "string" ? data.mesh_status : "";
        if (data.mesh_meta && typeof data.mesh_meta === "object") state.meshMeta = data.mesh_meta;
        else if (data.mesh_vertex_count !== undefined) state.meshMeta = data;
        if (st === "ready" || data.mesh_ready) {
            if (!state.waiting && !state.cached) return;
            state.meshStatus = "loading";
            updateMeshChrome();
            fetchAndLoadMesh(state.meshMeta || data);
            return;
        }
        if (st) state.meshStatus = st;
        state.meshError = typeof data.mesh_error === "string" ? data.mesh_error : "";
        if (typeof data.mesh_message === "string") state.meshMessage = data.mesh_message;
        if (st === "error") {
            state.meshReady = false;
            stopMeshTimer();
            meshRenderer.disposeResources();
        }
        refreshAll();
    }

    function layoutDraftImage() {
        // Source draft shown (fitted like the mesh view) while the 3D mesh is downloading / generating.
        if (!draftImg) return;
        const viewW = Math.max(120, viewport.clientWidth || viewport.offsetWidth || 240);
        const viewH = Math.max(120, viewport.clientHeight || viewport.offsetHeight || 200);
        const fit = computeFittedDraftRect(viewW, viewH, state.imgW || 1, state.imgH || 1);
        draftImg.style.left = fit.left + "px";
        draftImg.style.top = fit.top + "px";
        draftImg.style.width = fit.width + "px";
        draftImg.style.height = fit.height + "px";
    }

    function refreshAll() {
        yawInput.value = String(Math.round(state.yaw));
        pitchInput.value = String(Math.round(state.pitch));
        zoomInput.value = String(Math.round(state.zoom));
        if (panXInput) panXInput.value = String(Math.round(state.panX));
        if (panYInput) panYInput.value = String(Math.round(state.panY));

        yawVal.textContent = `${Math.round(state.yaw)}°`;
        pitchVal.textContent = `${Math.round(state.pitch)}°`;
        zoomVal.textContent = `${Math.round(state.zoom)}%`;
        if (panXVal) panXVal.textContent = `${Math.round(state.panX)}%`;
        if (panYVal) panYVal.textContent = `${Math.round(state.panY)}%`;

        // Status badge
        if (state.waiting) {
            statusBadge.textContent = "Waiting for Play";
            statusBadge.className = "ca-badge waiting";
        } else if (state.cached && state.hasImage) {
            statusBadge.textContent = "Ready (Cached)";
            statusBadge.className = "ca-badge cached";
        } else {
            statusBadge.textContent = state.hasImage ? "Ready" : "Idle";
            statusBadge.className = "ca-badge";
        }

        const canPlay = state.waiting && !state.submitting;
        const canRenderCached = !state.waiting && state.cached && state.hasImage && !state.submitting;
        playBtn.disabled = !(canPlay || canRenderCached);
        playBtn.textContent = canRenderCached ? "▶ Render Angle" : "▶ Play";
        skipBtn.disabled = !canPlay;
        playBtn.classList.toggle("active-pulse", canPlay);

        emptyMsg.style.display = state.hasImage ? "none" : "flex";

        const zone = getYawZoneInfo(state.yaw);
        zoneBadge.textContent = zone.label;
        zoneBadge.className = zone.isRear ? "ca-badge zone rear" : "ca-badge zone";

        const style = getPromptStyleFromNode(node, state.promptStyle);
        const scenePrompt = getScenePromptFromNode(node, state.scenePrompt);
        if (typeof updateVlmPromptChrome === "function") updateVlmPromptChrome();
        if (!state.promptManuallyEdited && vlmPromptIsCurrent()) {
            if (promptBox.value !== state.vlmPromptText) promptBox.value = state.vlmPromptText;
            promptBox.classList.add("vlm");
        } else if (!state.promptManuallyEdited) {
            promptBox.classList.remove("vlm");
            const effOri = effectiveDraftOrientation();
            promptBox.value = buildCameraPromptPreview(
                state.yaw, state.pitch, state.zoom, state.anchorX, state.anchorY, style, scenePrompt,
                state.sceneCard, effOri, state.panX, state.panY
            );
        }
        promptBox.classList.toggle("edited", state.promptManuallyEdited);

        const useMesh = usingMeshNow();
        meshCanvas.style.display = useMesh ? "block" : "none";
        if (draftImg) {
            const showDraft = !useMesh && state.hasImage && Boolean(draftImg.getAttribute("src"));
            draftImg.style.display = showDraft ? "block" : "none";
            if (showDraft) layoutDraftImage();
        }
        if (useMesh) {
            layoutAndRenderMesh();
        } else if (!state.hasCustomAnchor) {
            anchorDot.style.display = "none";
        }
        drawOrbitGizmo(gizmoCanvas, state.yaw, state.pitch, state.zoom, useMesh);
        updateDraftSelect();
        updateMeshChrome();
    }

    function loadImageFromUri(uri) {
        return new Promise((resolve, reject) => {
            if (!uri) {
                reject(new Error("Empty image URI"));
                return;
            }
            const img = new Image();
            img.crossOrigin = "anonymous";
            img.onload = () => resolve(img);
            img.onerror = (err) => reject(err);
            img.src = uri;
        });
    }

    function effectiveDraftOrientation() {
        if (state.draftOrientationOverride !== null && state.draftOrientationOverride !== undefined) return state.draftOrientationOverride;
        if (state.draftOrientation !== null && state.draftOrientation !== undefined) return state.draftOrientation;
        if (state.sceneCard && state.sceneCard.draft_orientation) return state.sceneCard.draft_orientation;
        return "relative";
    }

    function updateDraftSelect() {
        const eff = effectiveDraftOrientation();
        const pending = state.vlmStatus === "pending" && state.draftOrientationOverride === null && state.draftOrientation === null;
        if (vlmBadge) {
            if (pending && eff === "relative") {
                vlmBadge.textContent = "VLM: …";
                vlmBadge.className = "ca-badge vlm-pill pending";
            } else if (eff === "relative" || !ORIENTATION_SHORT[eff]) {
                vlmBadge.textContent = "VLM: Relative";
                vlmBadge.className = "ca-badge vlm-pill relative";
            } else {
                vlmBadge.textContent = `VLM: ${ORIENTATION_SHORT[eff]}`;
                vlmBadge.className = "ca-badge vlm-pill";
            }
        }
        if (!draftSelect) return;
        draftSelect.style.display = state.waiting ? "" : "none";
        if (draftSelect.value !== eff) draftSelect.value = eff;
        draftSelect.classList.toggle("pending", pending);
        if (pending && eff === "relative") {
            draftSelect.options[0].textContent = "Draft: analyzing…";
        } else {
            draftSelect.options[0].textContent = "Draft: Relative (No VLM)";
        }
    }
    function applySceneCard(data) {
        if (!data) return;
        state.sceneCard = data.scene_card && typeof data.scene_card === "object" ? data.scene_card : null;
        state.vlmStatus = typeof data.vlm_status === "string" ? data.vlm_status : (state.sceneCard ? "ready" : "unavailable");
        refreshAll();
    }

    async function applyWaitingPayload(data) {
        state.waiting = true;
        state.cached = false;
        state.submitting = false;
        state.anchorX = typeof data.anchor_x === "number" ? data.anchor_x : 0.5;
        state.anchorY = typeof data.anchor_y === "number" ? data.anchor_y : 0.5;
        state.promptStyle = data.prompt_style || state.promptStyle;
        state.scenePrompt = typeof data.scene_prompt === "string" ? data.scene_prompt : "";
        state.promptManuallyEdited = false;
        state.vlmPromptUsed = false;
        state.vlmPromptAngleKey = "";
        state.vlmPromptText = "";
        state.yaw = typeof data.horizontal === "number" ? data.horizontal : 0;
        state.pitch = typeof data.vertical === "number" ? data.vertical : 0;
        state.zoom = typeof data.zoom === "number" ? data.zoom : 0;

        state.sceneCard = data.scene_card && typeof data.scene_card === "object" ? data.scene_card : null;
        state.vlmStatus = typeof data.vlm_status === "string" ? data.vlm_status : "off";
        state.draftOrientation = null;
        state.draftOrientationOverride = null;
        state.panX = 0;
        state.panY = 0;
        state.hasCustomAnchor = false;
        state.pickingAnchor = false;
        viewport.classList.remove("picking");
        if (anchorBtn) { anchorBtn.classList.remove("on"); anchorBtn.textContent = "Anchor"; }
        state.meshFetchSeq++;
        state.meshReady = false;
        resetMeshStatusTimers();
        state.meshError = typeof data.mesh_error === "string" ? data.mesh_error : "";
        state.meshMessage = "";
        state.meshStatus = typeof data.mesh_status === "string" ? data.mesh_status : "pending";
        state.meshMeta = (data.mesh_vertex_count !== undefined) ? data : null;
        meshRenderer.disposeResources();

        if (data.preview_image) {
            state.imgW = data.width || state.imgW || 512;
            state.imgH = data.height || state.imgH || 512;
            if (draftImg) draftImg.src = data.preview_image;
            state.hasImage = true;
            try {
                const img = await loadImageFromUri(data.preview_image);
                state.imgW = data.width || img.naturalWidth || state.imgW;
                state.imgH = data.height || img.naturalHeight || state.imgH;
            } catch (err) {
                console.warn("[CameraAdjust] Failed to load draft image:", err);
            }
        }

        if (data.mesh_ready || data.mesh_status === "ready") {
            fetchAndLoadMesh(data);
        }
        refreshAll();
    }

    function clearWaitingState() {
        state.waiting = false;
        state.submitting = false;
        // Keep the loaded 3D mesh live in Cached mode so the user can queue more angles without re-running Pass 1!
        if (state.hasImage) {
            state.cached = true;
        } else {
            state.cached = false;
            state.meshFetchSeq++;
            state.meshReady = false;
            meshRenderer.disposeResources();
            resetMeshStatusTimers();
            if (state.meshStatus === "loading" || state.meshStatus === "pending" || state.meshStatus === "downloading") state.meshStatus = "off";
        }
        refreshAll();
    }

    function buildCurrentAnglePayload(skipped) {
        const isShifted =
            Math.abs(state.yaw) >= YAW_EPS ||
            Math.abs(state.pitch) >= PITCH_EPS ||
            Math.abs(state.zoom) >= ZOOM_EPS ||
            Math.abs(state.panX) >= PAN_EPS ||
            Math.abs(state.panY) >= PAN_EPS;
        let depthCaptureB64 = null;
        let clayB64 = null;
        if (!skipped && isShifted && usingMeshNow()) {
            // Crisp hardware Z-buffer depth from the low-poly mesh -> depth_map output.
            depthCaptureB64 = meshRenderer.captureDepthDataUrl(state.yaw, state.pitch, state.zoom, state.panX, state.panY);
            clayB64 = meshRenderer.renderClayDataURL(state, 512) || null;
        }
        return {
            node_id: String(node.id),
            horizontal: state.yaw,
            vertical: state.pitch,
            zoom: state.zoom,
            pan_x: state.panX,
            pan_y: state.panY,
            anchor_x: state.anchorX,
            anchor_y: state.anchorY,
            skipped: Boolean(skipped),
            custom_prompt: promptBox.value,
            custom_prompt_edited: Boolean(state.promptManuallyEdited),
            draft_orientation: effectiveDraftOrientation(),
            depth_capture_b64: depthCaptureB64 || null,
            clay_b64: clayB64,
            vlm_prompt_used: Boolean(!skipped && vlmPromptIsCurrent() && !state.promptManuallyEdited),
            prompt_edited: Boolean(state.promptManuallyEdited),
            view_kind: "3d_mesh",
        };
    }

    async function submitDecision(skipped) {
        if (!state.waiting || state.submitting) return;
        state.submitting = true;
        refreshAll();

        const bodyObj = buildCurrentAnglePayload(skipped);
        // Keep the loaded 3D mesh live in Cached mode so the user can render more angles
        // without re-running Pass 1 (mesh resources are freed when a new Pass 1 loads or node is removed).
        try {
            const resp = await api.fetchApi("/camera_adjust/resume", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(bodyObj),
            });
            if (!resp.ok) {
                const txt = await resp.text();
                console.warn("[CameraAdjust] /resume failed:", resp.status, txt);
            }
        } catch (err) {
            console.error("[CameraAdjust] /resume network error:", err);
        } finally {
            state.waiting = false;
            state.cached = Boolean(state.hasImage);
            state.submitting = false;
            refreshAll();
        }
    }

    async function renderCachedAngle() {
        if (state.waiting || !state.cached || !state.hasImage || state.submitting) return;
        state.submitting = true;
        refreshAll();

        const bodyObj = buildCurrentAnglePayload(false);
        const seedWidgets = findUpstreamSeedControlWidgets(node, app.graph);
        const savedValues = seedWidgets.map((w) => [w, w.value]);
        try {
            const resp = await api.fetchApi("/camera_adjust/set_pending_angle", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(bodyObj),
            });
            if (!resp.ok) {
                const txt = await resp.text();
                console.warn("[CameraAdjust] /set_pending_angle failed:", resp.status, txt);
                return;
            }
            // Temporarily pin upstream Pass 1 seed-control widgets to "fixed" so ComfyUI's native
            // cache skips Pass 1 completely (0.0s), while downstream Pass 2 keeps its own seed mode.
            for (const w of seedWidgets) {
                w.value = "fixed";
            }
            await app.queuePrompt(0, 1);
        } catch (err) {
            console.error("[CameraAdjust] Render Angle error:", err);
        } finally {
            for (const [w, origVal] of savedValues) {
                w.value = origVal;
            }
            state.submitting = false;
            refreshAll();
        }
    }


    // -----------------------------------------------------------------------
    // VLM Prompt from the rotated 3D view (draft + clay mesh / depth -> prompt)
    // -----------------------------------------------------------------------
    const vlmPromptBtn = q("vlm-prompt-btn");
    const vlmPromptStatus = q("vlm-prompt-status");
    state.vlmPromptUsed = false;
    state.vlmPromptAngleKey = "";
    state.vlmPromptText = "";
    state.vlmPromptBusy = false;
    let vlmPromptTimer = null;
    let vlmPromptStartedAt = 0;
    let vlmPromptClearTimer = null;

    function currentAngleKey() {
        return [state.yaw, state.pitch, state.zoom, state.panX, state.panY, state.anchorX, state.anchorY]
            .map((v) => (Number(v) || 0).toFixed(2)).join("|");
    }

    function vlmPromptIsCurrent() {
        if (!vlmPromptUiReady) return false;
        return Boolean(state.vlmPromptUsed && state.vlmPromptText && state.vlmPromptAngleKey === currentAngleKey());
    }

    function setVlmPromptStatus(text, kind) {
        if (!vlmPromptStatus) return;
        vlmPromptStatus.textContent = text || "";
        vlmPromptStatus.className = "ca-vlm-prompt-status" + (kind ? " " + kind : "");
    }

    function stopVlmPromptTimer() {
        if (vlmPromptTimer) { clearInterval(vlmPromptTimer); vlmPromptTimer = null; }
    }

    function getVlmModelFromNode() {
        const w = node?.widgets?.find((x) => x.name === "vlm_model");
        return w && typeof w.value === "string" && w.value ? w.value : "Auto";
    }

    function captureVlmViews() {
        let clay = "";
        let depth = "";
        let kind = "";
        if (usingMeshNow()) {
            clay = meshRenderer.renderClayDataURL(state, 512) || "";
            depth = meshRenderer.captureDepthDataUrl(state.yaw, state.pitch, state.zoom, state.panX, state.panY) || "";
            kind = clay ? "3d_mesh" : "depth";
        }
        return { clay, depth, kind };
    }

    function updateVlmPromptChrome() {
        if (!vlmPromptUiReady || !vlmPromptBtn) return;
        const active = Boolean((state.waiting || state.cached) && state.hasImage);
        vlmPromptBtn.disabled = !active || state.vlmPromptBusy || state.submitting;
        if (state.vlmPromptUsed && !vlmPromptIsCurrent() && !state.vlmPromptBusy) {
            state.vlmPromptUsed = false;
            state.vlmPromptAngleKey = "";
            state.vlmPromptText = "";
            setVlmPromptStatus("", "");
        }
    }

    async function requestVlmPrompt() {
        if (!vlmPromptBtn || state.vlmPromptBusy || state.submitting) return;
        if (!((state.waiting || state.cached) && state.hasImage)) return;
        const views = captureVlmViews();
        if (!views.clay && !views.depth) {
            setVlmPromptStatus("No 3D view available yet", "err");
            return;
        }
        const angleKey = currentAngleKey();
        state.vlmPromptBusy = true;
        vlmPromptBtn.disabled = true;
        if (vlmPromptClearTimer) { clearTimeout(vlmPromptClearTimer); vlmPromptClearTimer = null; }
        vlmPromptStartedAt = performance.now();
        setVlmPromptStatus("VLM writing prompt... · 0.0s", "busy");
        stopVlmPromptTimer();
        vlmPromptTimer = setInterval(() => {
            setVlmPromptStatus("VLM writing prompt... · " + ((performance.now() - vlmPromptStartedAt) / 1000).toFixed(1) + "s", "busy");
        }, 100);
        try {
            const resp = await api.fetchApi("/camera_adjust/vlm_prompt", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    node_id: String(node.id),
                    yaw: state.yaw,
                    pitch: state.pitch,
                    zoom: state.zoom,
                    pan_x: state.panX,
                    pan_y: state.panY,
                    scene_prompt: getScenePromptFromNode(node, state.scenePrompt),
                    vlm_model: getVlmModelFromNode(),
                    clay_b64: views.clay || null,
                    depth_b64: views.depth || null,
                    view_kind: views.kind,
                }),
            });
            let data = null;
            try { data = await resp.json(); } catch (e) { data = null; }
            stopVlmPromptTimer();
            const secs = ((performance.now() - vlmPromptStartedAt) / 1000).toFixed(1);
            if (resp.ok && data && data.ok && typeof data.prompt === "string" && data.prompt.trim()) {
                promptBox.value = data.prompt.trim();
                state.vlmPromptText = promptBox.value;
                state.vlmPromptUsed = true;
                state.vlmPromptAngleKey = angleKey;
                state.promptManuallyEdited = false;
                promptBox.classList.remove("edited");
                promptBox.classList.add("vlm");
                if (angleKey !== currentAngleKey()) {
                    setVlmPromptStatus("Angle changed · click again", "err");
                    state.vlmPromptUsed = false;
                } else {
                    setVlmPromptStatus("VLM prompt ready · " + secs + "s", "ok");
                }
            } else {
                const msg = (data && data.error) ? String(data.error) : ("HTTP " + resp.status);
                setVlmPromptStatus("VLM prompt failed: " + msg.slice(0, 80), "err");
            }
        } catch (err) {
            stopVlmPromptTimer();
            setVlmPromptStatus("VLM prompt failed: " + String(err && err.message ? err.message : err).slice(0, 80), "err");
        } finally {
            state.vlmPromptBusy = false;
            updateVlmPromptChrome();
        }
    }

    if (vlmPromptBtn) {
        vlmPromptBtn.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            requestVlmPrompt();
        });
    }
    vlmPromptUiReady = true;

    // -----------------------------------------------------------------------
    // UI Events
    // -----------------------------------------------------------------------
    promptBox.addEventListener("input", () => {
        state.promptManuallyEdited = true;
        state.vlmPromptUsed = false;
        promptBox.classList.remove("vlm");
        promptBox.classList.add("edited");
    });

    yawInput.addEventListener("input", () => {
        state.yaw = parseFloat(yawInput.value) || 0;
        state.promptManuallyEdited = false;
        refreshAll();
    });
    yawInput.addEventListener("change", () => {
    });
    pitchInput.addEventListener("input", () => {
        state.pitch = parseFloat(pitchInput.value) || 0;
        state.promptManuallyEdited = false;
        refreshAll();
    });
    pitchInput.addEventListener("change", () => {
    });
    zoomInput.addEventListener("input", () => {
        state.zoom = parseFloat(zoomInput.value) || 0;
        state.promptManuallyEdited = false;
        refreshAll();
    });
    zoomInput.addEventListener("change", () => {
    });
    playBtn.addEventListener("click", () => {
        if (state.waiting) {
            submitDecision(false);
        } else if (state.cached) {
            renderCachedAngle();
        }
    });
    skipBtn.addEventListener("click", () => submitDecision(true));
    function resetCameraToDraft() {
        state.yaw = 0;
        state.pitch = 0;
        state.zoom = 0;
        state.panX = 0;
        state.panY = 0;
        state.anchorX = 0.5;
        state.anchorY = 0.5;
        state.hasCustomAnchor = false;
        state.pickingAnchor = false;
        if (meshRenderer) meshRenderer.setOrbitTarget(null);
        viewport.classList.remove("picking");
        if (anchorBtn) {
            anchorBtn.classList.remove("on");
            anchorBtn.textContent = "Anchor";
        }
        state.promptManuallyEdited = false;
        refreshAll();
    }

    resetBtn.addEventListener("click", () => {
        resetCameraToDraft();
    });

    if (anchorBtn) {
        anchorBtn.addEventListener("click", (e) => {
            e.preventDefault();
            state.pickingAnchor = !state.pickingAnchor;
            viewport.classList.toggle("picking", state.pickingAnchor);
            anchorBtn.classList.toggle("on", state.pickingAnchor);
            anchorBtn.textContent = state.pickingAnchor ? "Click Subject..." : (state.hasCustomAnchor ? "Anchor ✓" : "Anchor");
        });
    }

    function applyOrientationOverride(nextOri) {
        state.draftOrientationOverride = nextOri;
        state.draftOrientation = nextOri;
        state.promptManuallyEdited = false;
        promptBox.classList.remove("edited");
        refreshAll();
    }

    if (vlmBadge) {
        vlmBadge.addEventListener("click", () => {
            const cur = effectiveDraftOrientation();
            const idx = ORIENTATION_CYCLE.indexOf(cur);
            const next = ORIENTATION_CYCLE[(idx + 1) % ORIENTATION_CYCLE.length];
            applyOrientationOverride(next);
        });
    }

    if (draftSelect) {
        draftSelect.addEventListener("change", () => {
            applyOrientationOverride(normalizeOrientation(draftSelect.value) || "relative");
        });
    }

    // Mouse drag to orbit Yaw/Pitch
    let dragging = false;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragStartYaw = 0;
    let dragStartPitch = 0;

    if (panXInput) {
        panXInput.addEventListener("input", () => {
            state.panX = Number(panXInput.value) || 0;
            state.promptManuallyEdited = false;
            refreshAll();
        });
    }
    if (panYInput) {
        panYInput.addEventListener("input", () => {
            state.panY = Number(panYInput.value) || 0;
            state.promptManuallyEdited = false;
            refreshAll();
        });
    }
    function pickAnchorAtClientPos(clientX, clientY) {
        // Raycast into the 3D mesh so the orbit pivots around the clicked surface point.
        if (!usingMeshNow()) return false;
        const r = meshCanvas.getBoundingClientRect();
        if (r.width <= 1 || r.height <= 1) return false;
        const normU = Math.max(0.0, Math.min(1.0, (clientX - r.left) / r.width));
        const normV = Math.max(0.0, Math.min(1.0, (clientY - r.top) / r.height));
        const pt = meshRenderer.pick3DPoint(normU, normV, state.yaw, state.pitch, state.zoom, state.panX, state.panY);
        if (!pt) return false;
        meshRenderer.setOrbitTarget(pt);
        state.anchorX = normU;
        state.anchorY = normV;
        state.hasCustomAnchor = true;
        state.pickingAnchor = false;
        viewport.classList.remove("picking");
        if (anchorBtn) {
            anchorBtn.classList.remove("on");
            anchorBtn.textContent = "Anchor ✓";
        }
        state.promptManuallyEdited = false;
        refreshAll();
        return true;
    }

    viewport.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        e.stopPropagation();
    });

    let dragMode = null; // "orbit" | "pan"
    let dragStartPanX = 0;
    let dragStartPanY = 0;

    viewport.addEventListener("pointerdown", (e) => {
        if (e.button === 0 && (state.pickingAnchor || e.shiftKey)) {
            e.preventDefault();
            e.stopPropagation();
            pickAnchorAtClientPos(e.clientX, e.clientY);
            return;
        }
        if (e.button === 2 || e.button === 1) {
            e.preventDefault();
            dragging = true;
            dragMode = "pan";
            dragStartX = e.clientX;
            dragStartY = e.clientY;
            dragStartPanX = state.panX;
            dragStartPanY = state.panY;
            viewport.setPointerCapture?.(e.pointerId);
            return;
        }
        if (e.button !== 0) return;
        dragging = true;
        dragMode = "orbit";
        dragStartX = e.clientX;
        dragStartY = e.clientY;
        dragStartYaw = state.yaw;
        dragStartPitch = state.pitch;
        viewport.setPointerCapture?.(e.pointerId);
    });

    viewport.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - dragStartX;
        const dy = e.clientY - dragStartY;
        if (dragMode === "pan") {
            const vr = viewport.getBoundingClientRect();
            const sx = 180.0 / Math.max(120, vr.width);
            const sy = 180.0 / Math.max(120, vr.height);
            // Intuitive pan: dragging right moves scene right (shifts camera left => -panX),
            // dragging down moves scene down (shifts camera up => +panY).
            state.panX = Math.max(-100, Math.min(100, dragStartPanX - dx * sx));
            state.panY = Math.max(-100, Math.min(100, dragStartPanY + dy * sy));
        } else {
            state.yaw = Math.max(-180, Math.min(180, dragStartYaw + dx * 0.45));
            state.pitch = Math.max(-60, Math.min(60, dragStartPitch + dy * 0.30));
        }
        state.promptManuallyEdited = false;
        refreshAll();
    });

    const endDrag = (e) => {
        if (!dragging) return;
        dragging = false;
        dragMode = null;
        viewport.releasePointerCapture?.(e.pointerId);
    };
    viewport.addEventListener("pointerup", endDrag);
    viewport.addEventListener("pointercancel", endDrag);

    // Scroll wheel to Zoom
    viewport.addEventListener("wheel", (e) => {
        e.preventDefault();
        const delta = e.deltaY < 0 ? 4 : -4;
        state.zoom = Math.max(-50, Math.min(50, state.zoom + delta));
        state.promptManuallyEdited = false;
        refreshAll();
        // Wheel has no "release" event: treat 450 ms of no scrolling as the release.
    }, { passive: false });

    // Double-click resets orbit
    viewport.addEventListener("dblclick", () => {
        resetCameraToDraft();
    });

    // Resize observer keeps WebGL crisp when user resizes the node
    const resizeObserver = new ResizeObserver(() => {
        refreshAll();
    });
    resizeObserver.observe(viewport);

    // Add DOM widget to ComfyUI node
    const BASE_PROMPT_H = 56;
    const BASE_WIDGET_H = 610;
    let lastExtraPromptH = 0;
    const widget = node.addDOMWidget("camera_adjust_ui", "custom", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => BASE_WIDGET_H + lastExtraPromptH,
    });
    widget.computeSize = (width) => [Math.max(400, width || 430), BASE_WIDGET_H + lastExtraPromptH];

    // Grow/shrink node height smoothly when user drags the prompt textarea resize handle
    const promptResizeObserver = new ResizeObserver(() => {
        const curH = promptBox.offsetHeight || BASE_PROMPT_H;
        const extra = Math.max(0, Math.round(curH - BASE_PROMPT_H));
        if (Math.abs(extra - lastExtraPromptH) < 2) return;
        const delta = extra - lastExtraPromptH;
        lastExtraPromptH = extra;
        if (node.size) {
            const minH = node.computeSize ? node.computeSize()[1] : (660 + extra);
            const nextH = Math.max(minH, (node.size[1] || minH) + delta);
            node.setSize?.([node.size[0], nextH]);
            node.setDirtyCanvas?.(true, true);
        }
    });
    promptResizeObserver.observe(promptBox);

    // Clamp node resize so the DOM panel and Play/Skip/Reset buttons never overflow the node frame
    const origOnResize = node.onResize;
    node.onResize = function (size) {
        const minSize = this.computeSize ? this.computeSize() : [430, 680];
        const minW = Math.max(400, minSize[0] || 400);
        const minH = Math.max(730, minSize[1] || 730);
        if (size) {
            if (size[0] < minW) size[0] = minW;
            if (size[1] < minH) size[1] = minH;
        }
        return origOnResize?.apply(this, arguments);
    };

    // Fit initial node height tightly to widgets + DOM panel (avoid extra bottom gap)
    const computed = node.computeSize ? node.computeSize() : [460, 790];
    const targetW = Math.max(node.size?.[0] || 0, 460, computed[0] || 460);
    const targetH = Math.max(computed[1] || 790, 750);
    if (!node.size || node.size[0] < targetW || node.size[1] < targetH) {
        node.setSize?.([targetW, Math.max(node.size?.[1] || 0, targetH)]);
    }

    const controller = {
        node,
        applyWaitingPayload,
        clearWaitingState,
        refreshAll,
        applySceneCard,
        handleMeshStatus,
        dispose() {
            meshRenderer.dispose();
            resetMeshStatusTimers();
            resizeObserver.disconnect();
        },
        async syncFromServer() {
            try {
                const resp = await api.fetchApi(`/camera_adjust/state?node_id=${encodeURIComponent(String(node.id))}`);
                if (!resp.ok) return;
                const data = await resp.json();
                if (data && data.waiting) {
                    await applyWaitingPayload(data);
                }
            } catch {
                // Ignore transient errors on startup
            }
        },
    };

    // Reconnect automatically if the browser was refreshed while paused
    setTimeout(() => controller.syncFromServer(), 180);
    setTimeout(() => controller.refreshAll(), 60);

    return controller;
}

// Walk node.inputs backwards recursively to find all upstream Pass 1 seed-control widgets
// (never modifies startNode itself or any downstream Pass 2 nodes).
function findUpstreamSeedControlWidgets(startNode, graph) {
    const found = [];
    if (!startNode || !graph) return found;
    const links = graph.links;
    const getLink = (lid) => {
        if (lid === null || lid === undefined || !links) return null;
        if (typeof links.get === "function") return links.get(lid) || null;
        return links[lid] || null;
    };
    const getNode = (nid) => {
        if (nid === null || nid === undefined) return null;
        if (typeof graph.getNodeById === "function") return graph.getNodeById(nid) || null;
        return graph._nodes_by_id?.[nid] || null;
    };
    const visited = new Set([startNode.id]);
    const queue = [startNode];
    while (queue.length > 0) {
        const cur = queue.shift();
        const inputs = cur && Array.isArray(cur.inputs) ? cur.inputs : [];
        for (const inp of inputs) {
            const lid = inp?.link;
            if (lid === null || lid === undefined) continue;
            const link = getLink(lid);
            if (!link) continue;
            const originId = Array.isArray(link) ? link[1] : link.origin_id;
            if (originId === null || originId === undefined || visited.has(originId)) continue;
            visited.add(originId);
            const up = getNode(originId);
            if (!up) continue;
            const widgets = Array.isArray(up.widgets) ? up.widgets : [];
            for (const w of widgets) {
                if (w && (w.name === "control_after_generate" || w.name === "control_before_generate")) {
                    found.push(w);
                }
            }
            queue.push(up);
        }
    }
    return found;
}

// ---------------------------------------------------------------------------
// Register ComfyUI Extension
// ---------------------------------------------------------------------------
app.registerExtension({
    name: "ComfyUI.CameraAdjust",

    async setup() {
        api.addEventListener("camera_adjust.waiting", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl) {
                ctrl.applyWaitingPayload(data);
            }
        });

        api.addEventListener("camera_adjust.scene_card", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl && ctrl.applySceneCard) {
                ctrl.applySceneCard(data);
            }
        });

        api.addEventListener("camera_adjust.mesh_status", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl && ctrl.handleMeshStatus) {
                ctrl.handleMeshStatus(data);
            }
        });

        api.addEventListener("camera_adjust.resumed", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl) {
                ctrl.clearWaitingState();
            }
        });

        api.addEventListener("camera_adjust.replayed", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl) {
                ctrl.refreshAll();
            }
        });

        api.addEventListener("execution_interrupted", () => {
            for (const ctrl of nodeControllers) {
                ctrl.clearWaitingState();
            }
        });
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            if (this._cameraAdjustCtrl) {
                this._cameraAdjustCtrl.dispose();
                nodeControllers.delete(this._cameraAdjustCtrl);
            }
            const ctrl = createCameraAdjustWidget(this);
            this._cameraAdjustCtrl = ctrl;
            nodeControllers.add(ctrl);
            return r;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            if (this._cameraAdjustCtrl) {
                setTimeout(() => this._cameraAdjustCtrl?.syncFromServer(), 200);
            }
            return r;
        };

        const origResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function (size) {
            if (size) {
                size[0] = Math.max(size[0], 410);
                size[1] = Math.max(size[1], 590);
            }
            const r = origResize ? origResize.apply(this, arguments) : undefined;
            if (this._cameraAdjustCtrl) this._cameraAdjustCtrl.refreshAll();
            return r;
        };

        const origRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._cameraAdjustCtrl) {
                this._cameraAdjustCtrl.dispose();
                nodeControllers.delete(this._cameraAdjustCtrl);
                this._cameraAdjustCtrl = null;
            }
            return origRemoved ? origRemoved.apply(this, arguments) : undefined;
        };
    },
});
