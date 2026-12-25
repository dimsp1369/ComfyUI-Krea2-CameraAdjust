/**
 * ComfyUI-CameraAdjust — Pure self-contained WebGL 3D/2.5D interactive camera widget.
 * Zero external libraries. Works completely offline inside any ComfyUI installation.
 */

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_TYPE = "InteractiveCameraAdjust";
const GRID_SEGMENTS = 160; // 161 x 161 = 25,921 vertices (fits in Uint16Array)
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
// Prompt builder mirror (live preview matching nodes.py build_camera_prompt)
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
const PREVIEW_ORBIT_MAX_DELTA_YAW = 65.0;
const PREVIEW_ORBIT_MAX_DELTA_PITCH = 45.0;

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
        return { phrase: `front three-quarter view from the ${where} of the ${subject}, showing ${front} and ${side}`, isRear: false };
    }
    if (a < 112.5) {
        const where = targetAz > 0 ? "right" : "left";
        if (secondary) {
            return { phrase: `full side profile view from the ${where} of both the ${subject} and ${secondary}, showing ${side}`, isRear: false };
        }
        return { phrase: `full side profile view from the ${where} of the ${subject}, showing ${side}`, isRear: false };
    }
    let oppClause = "";
    if (opposite) oppClause = `, exposing ${opposite}`;
    else if (secondary) oppClause = `, viewing the far opposite side of the ${secondary}`;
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

const REF3D_FAITHFUL_BASE_PROMPT = "Faithfully re-render and refine the exact 3D camera viewpoint, perspective, framing, and placement of all subjects and objects shown in Image 1. Transfer the sharp details, character identity, clothing, vehicle or object design, textures, lighting, colors, and visual style from Image 2, and naturally reconstruct any soft or blurred background regions to match Image 2 without altering the camera angle or rotating subjects away from Image 1.";

function build3dRefPrompt(scenePrompt = "", sceneCard = null, promptStyle = "Universal Edit (Preserve Scene)") {
    const s = String(promptStyle || "").trim().toLowerCase();
    const isShort = s === "short" || s === "camera" || s === "camera only" || s === "camera only (short)" || s === "short camera only";
    if (isShort) return REF3D_FAITHFUL_BASE_PROMPT;
    const spOriginal = String(scenePrompt || "").trim();
    const cleaned = spOriginal ? stripCameraConflicts(spOriginal) : "";
    if (cleaned) return `${REF3D_FAITHFUL_BASE_PROMPT}\n\n${cleaned}`;
    const styleSummary = cardText(sceneCard, "style_summary", "");
    if (styleSummary) {
        let tail = styleSummary.replace(/\s+$/, "");
        if (tail && !/[.!?]$/.test(tail)) tail += ".";
        return `${REF3D_FAITHFUL_BASE_PROMPT}\n\nStyle & environment details: ${tail}`;
    }
    return REF3D_FAITHFUL_BASE_PROMPT;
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
        if (secondary) {
            clauses.push(
                `reverse-angle camera orbit: the camera has moved around the entire 3D scene to the far opposite side of ${targetPhrase}, reversing the vehicle/object orientation, left/right placement, and foreground/background perspective relative to the reference image`
            );
        } else {
            clauses.push(
                `reverse-angle camera orbit: the camera has moved around the entire 3D scene to the far opposite side of the ${subject}, reversing left/right placement and foreground/background perspective relative to the reference image`
            );
        }
    } else if (sceneAware && hAbs >= 65.0 && secondary) {
        clauses.push(`orbiting around both the ${subject} and ${secondary} so their angles rotate together with the scene`);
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
            if (vAbs >= 42) clauses.push("raise the camera to a steep overhead bird's-eye view looking down");
            else if (vAbs >= 22) clauses.push("raise the camera to a high-angle viewpoint looking down from above");
            else clauses.push("raise the camera to a slightly higher angle looking down");
        } else {
            if (vAbs >= 42) clauses.push("drop the camera to a dramatic ground-level worm's-eye view looking up");
            else if (vAbs >= 22) clauses.push("lower the camera to a low-angle viewpoint looking upward");
            else clauses.push("lower the camera to a slightly lower angle looking up");
        }
    }

    if (sceneAware && vc >= TOP_DETAILS_MIN_PITCH_DEG) {
        const top = cardText(sceneCard, "top_details", "");
        if (top) clauses.push(`showing ${top}`);
    }

    if (zAbs >= ZOOM_EPS) {
        if (zc > 0) {
            if (zAbs >= 25) clauses.push("zoom in close for a tight close-up shot");
            else clauses.push("move the camera closer for a tighter medium close-up");
        } else {
            if (zAbs >= 25) clauses.push("pull the camera far back for a wide establishing shot");
            else clauses.push("pull the camera back for a wider medium-wide shot");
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
            : "shift camera downward, framing the subject higher in the frame");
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
        anchorNote = `, pivoting around the ${vPos}-${hPos} area of the frame`;
    }

    const s = String(promptStyle || "").trim().toLowerCase();
    const isShort = s === "short" || s === "camera" || s === "camera only" || s === "camera only (short)" || s === "short camera only";
    let merged;
    if (isShort) {
        const base = `${action}${anchorNote}`;
        merged = sp ? `${base}. Preserve: ${sp}` : base;
    } else if (isReverseAngle) {
        const keepWho = secondary ? `${subject} and ${secondary}` : subject;
        const keep = `Keep the same identity, outfit or design details, materials, lighting, colors, and visual style of ${keepWho}, while completely re-rendering the 3D camera viewpoint, vehicle/object angle, and reversed background layout — do not copy the reference image's original composition or keep the subject/object facing the same way.`;
        const base = `${action}${anchorNote}. ${keep}`;
        merged = sp ? `${base} Style & environment details: ${sp}` : base;
    } else if (hAbs >= LARGE_ORBIT_YAW_DEG) {
        const keep = `Keep the same ${subject}, environment, lighting, colors, and visual style as the reference image, completely re-rendering the 3D camera viewpoint and object orientation rather than keeping the original composition.`;
        const base = `${action}${anchorNote}. ${keep}`;
        merged = sp ? `${base} Preserve these scene details: ${sp}` : base;
    } else {
        const keep = "Keep the exact same subject, environment, lighting, colors, and visual style from the reference image.";
        const base = `${action}${anchorNote}. ${keep}`;
        merged = sp ? `${base} Preserve these scene details: ${sp}` : base;
    }
    if (sp && isReverseAngle) {
        let tail = merged.replace(/\s+$/, "");
        if (tail && !/[.!?]$/.test(tail)) tail += ".";
        merged = `${tail} Final camera instruction: reverse-angle view strictly from behind ${targetPhrase} with the face and front completely out of view, opposite side of the scene and reversed background perspective${anchorNote}.`;
    } else if (sp && wordCount(sp) > LONG_SCENE_PROMPT_WORDS) {
        let tail = merged.replace(/\s+$/, "");
        if (tail && !/[.!?]$/.test(tail)) tail += ".";
        merged = `${tail} Final camera instruction: ${action}${anchorNote}.`;
    }
    return merged;
}

// ---------------------------------------------------------------------------
// WebGL Shader Sources
// ---------------------------------------------------------------------------
const VERTEX_SHADER_SRC = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

attribute vec2 a_uv;

uniform mat4 u_mvp;
uniform sampler2D u_depthTex;
uniform float u_hasDepth;
uniform float u_depthStrength;
uniform float u_pivotDepth;
uniform float u_planeW;
uniform float u_planeH;
uniform vec2 u_anchor;

varying vec2 v_uv;
varying float v_depth;

void main() {
    v_uv = a_uv;
    float d = u_hasDepth > 0.5 ? texture2D(u_depthTex, a_uv).r : 0.0;
    v_depth = d;

    float x = (a_uv.x - 0.5) * u_planeW;
    float y = (0.5 - a_uv.y) * u_planeH;
    float z = u_hasDepth > 0.5 ? (d - u_pivotDepth) * u_depthStrength : 0.0;

    // Shift geometry so the focal anchor sits cleanly at the local origin (0, 0, 0)
    float ax = (u_anchor.x - 0.5) * u_planeW;
    float ay = (0.5 - u_anchor.y) * u_planeH;

    gl_Position = u_mvp * vec4(x - ax, y - ay, z, 1.0);
}
`;

const FRAGMENT_SHADER_SRC = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

uniform sampler2D u_colorTex;
uniform float u_hasImage;
uniform float u_hasDepth;
uniform float u_depthStrength;
uniform sampler2D u_depthTex;
uniform vec2 u_texelSize;

varying vec2 v_uv;
varying float v_depth;

void main() {
    if (u_hasImage < 0.5) {
        gl_FragColor = vec4(0.11, 0.12, 0.16, 1.0);
        return;
    }

    vec4 col = texture2D(u_colorTex, clamp(v_uv, 0.0, 1.0));

    // Gentle edge fade only when extreme 3D depth relief stretches a cliff triangle
    if (u_hasDepth > 0.5 && u_depthStrength > 0.01) {
        float dL = texture2D(u_depthTex, clamp(v_uv - vec2(u_texelSize.x, 0.0), 0.0, 1.0)).r;
        float dR = texture2D(u_depthTex, clamp(v_uv + vec2(u_texelSize.x, 0.0), 0.0, 1.0)).r;
        float dU = texture2D(u_depthTex, clamp(v_uv - vec2(0.0, u_texelSize.y), 0.0, 1.0)).r;
        float dD = texture2D(u_depthTex, clamp(v_uv + vec2(0.0, u_texelSize.y), 0.0, 1.0)).r;
        float grad = max(abs(dR - dL), abs(dD - dU));
        float stretch = smoothstep(0.16, 0.42, grad * u_depthStrength * 2.2);
        vec3 bg = vec3(0.07, 0.08, 0.10);
        col.rgb = mix(col.rgb, bg, stretch * 0.45);
    }

    gl_FragColor = vec4(col.rgb, 1.0);
}
`;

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
// ---------------------------------------------------------------------------
// Option 3: lazy on-release live preview helpers
// ---------------------------------------------------------------------------
const LIVE_DEBOUNCE_MS = 450;
const LIVE_POLL_MS = 700;
const LIVE_NEUTRAL_EPS = 5.0;

const PAN_EPS = 2.0;

function isNeutralCamera(yaw, pitch, zoom, panX = 0, panY = 0) {
    return (
        Math.abs(yaw) < LIVE_NEUTRAL_EPS
        && Math.abs(pitch) < LIVE_NEUTRAL_EPS
        && Math.abs(zoom) < LIVE_NEUTRAL_EPS
        && Math.abs(panX) < PAN_EPS
        && Math.abs(panY) < PAN_EPS
    );
}

function sameCamera(a, b) {
    if (!a || !b) return false;
    return (
        Math.abs(a.yaw - b.yaw) < 0.51
        && Math.abs(a.pitch - b.pitch) < 0.51
        && Math.abs(a.zoom - b.zoom) < 0.51
        && Math.abs((a.panX || 0) - (b.panX || 0)) < 0.51
        && Math.abs((a.panY || 0) - (b.panY || 0)) < 0.51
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
// Embedded Zero-Dependency WebGL 1.0 3D Gaussian Splatting Renderer
// Compatible with Windows ANGLE WebGL 1.0 (no #version 300 es, no usampler2D).
// Uses ANGLE_instanced_arrays + OES_texture_float + inline Blob Web Worker
// 16-bit counting sort (front-to-back) matching OpenCV (+x right, +y down, +z forward).
// ---------------------------------------------------------------------------
const SPLAT_VERTEX_SHADER = `#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

attribute vec2 a_quadPos;
attribute float a_index;

uniform sampler2D u_tex0;
uniform sampler2D u_tex1;
uniform sampler2D u_tex2;
uniform sampler2D u_texCol;
uniform float u_texW;
uniform float u_texH;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_viewport;
uniform vec2 u_focal;
uniform float u_depthMode;
uniform float u_invZNear;
uniform float u_invZFar;

varying vec4 v_color;
varying vec2 v_pos;

void main() {
    float idx = floor(a_index + 0.5);
    float ty = floor(idx / u_texW);
    float tx = idx - ty * u_texW;
    vec2 uv = vec2((tx + 0.5) / u_texW, (ty + 0.5) / u_texH);

    vec4 d0 = texture2D(u_tex0, uv);
    vec4 d1 = texture2D(u_tex1, uv);
    vec4 d2 = texture2D(u_tex2, uv);
    vec4 col = texture2D(u_texCol, uv);

    vec4 cam = u_view * vec4(d0.xyz, 1.0);
    vec4 pos2d = u_proj * cam;

    // Cull behind camera or far outside clip frustum
    if (cam.z <= 0.1 || col.a < 0.008) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_color = vec4(0.0);
        v_pos = vec2(0.0);
        return;
    }
    vec2 vCenter = pos2d.xy / pos2d.w;
    if (abs(vCenter.x) > 1.35 || abs(vCenter.y) > 1.35) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_color = vec4(0.0);
        v_pos = vec2(0.0);
        return;
    }

    // 3D covariance matrix (symmetric: cov00, cov01, cov02, cov11, cov12, cov22)
    mat3 Vrk = mat3(
        d0.w, d1.x, d1.y,
        d1.x, d1.z, d1.w,
        d1.y, d1.w, d2.x
    );

    // Clamp extreme camera-space coordinates for stable Jacobian
    float z = cam.z;
    float z2 = z * z;
    float limX = 1.3 * (0.5 * u_viewport.x / max(u_focal.x, 1.0));
    float limY = 1.3 * (0.5 * u_viewport.y / max(u_focal.y, 1.0));
    float tx_c = clamp(cam.x / z, -limX, limX) * z;
    float ty_c = clamp(cam.y / z, -limY, limY) * z;

    // Column-major Jacobian transpose matches antimatter15/splat OpenCV convention
    mat3 J = mat3(
        u_focal.x / z, 0.0, -(u_focal.x * tx_c) / z2,
        0.0, -u_focal.y / z, (u_focal.y * ty_c) / z2,
        0.0, 0.0, 0.0
    );

    // Extract 3x3 view rotation (transpose manually for WebGL 1.0 GLSL)
    mat3 R = mat3(u_view[0].xyz, u_view[1].xyz, u_view[2].xyz);
    mat3 RT = mat3(
        R[0][0], R[1][0], R[2][0],
        R[0][1], R[1][1], R[2][1],
        R[0][2], R[1][2], R[2][2]
    );
    mat3 T = RT * J;
    mat3 TT = mat3(
        T[0][0], T[1][0], T[2][0],
        T[0][1], T[1][1], T[2][1],
        T[0][2], T[1][2], T[2][2]
    );
    mat3 cov2d = TT * Vrk * T;

    // Standard EWA low-pass antialiasing filter (prevents sub-pixel shimmering/holes)
    float a = cov2d[0][0] + 0.3;
    float b = cov2d[0][1];
    float c = cov2d[1][1] + 0.3;

    float mid = 0.5 * (a + c);
    float disc = max(0.0, 0.25 * (a - c) * (a - c) + b * b);
    float radius = sqrt(disc);
    float lambda1 = max(mid + radius, 0.1);
    float lambda2 = max(mid - radius, 0.1);

    vec2 diagVec = (abs(b) < 1e-6 && abs(lambda1 - a) < 1e-6)
        ? vec2(1.0, 0.0)
        : normalize(vec2(b, lambda1 - a));
    float maxPx = 512.0;
    vec2 majorAxis = min(sqrt(2.0 * lambda1), maxPx) * diagVec;
    vec2 minorAxis = min(sqrt(2.0 * lambda2), maxPx) * vec2(diagVec.y, -diagVec.x);

    if (u_depthMode > 0.5) {
        float invZ = 1.0 / max(cam.z, 0.05);
        float d = clamp((invZ - u_invZFar) / max(u_invZNear - u_invZFar, 1e-4), 0.0, 1.0);
        v_color = vec4(d, d, d, col.a);
    } else {
        v_color = col;
    }
    v_pos = a_quadPos;
    vec2 offsetNdc = (a_quadPos.x * majorAxis + a_quadPos.y * minorAxis) * (2.0 / u_viewport);
    gl_Position = vec4(vCenter + offsetNdc, 0.0, 1.0);
}
`;

const SPLAT_FRAGMENT_SHADER = `#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

varying vec4 v_color;
varying vec2 v_pos;

void main() {
    float A = -dot(v_pos, v_pos);
    if (A < -4.0) discard;
    float B = exp(A) * v_color.a;
    if (B < 0.004) discard;
    gl_FragColor = vec4(B * v_color.rgb, B);
}
`;

function createSplatSortWorkerSource() {
    return `
let positions = null;
let count = 0;
let lastDir = [0, 0, 0];
let lastT = 1e9;
let sorting = false;
let pendingViewZ = null;
let depthBuf = null;
let countsBuf = null;
let startsBuf = null;

function runSort(vz) {
    if (!positions || count === 0) return;
    const len = Math.hypot(vz[0], vz[1], vz[2]) || 1.0;
    const dx = vz[0] / len, dy = vz[1] / len, dz = vz[2] / len;
    const dot = lastDir[0] * dx + lastDir[1] * dy + lastDir[2] * dz;
    if (dot > 0.9999 && Math.abs(lastT - vz[3]) < 0.01) return;
    lastDir = [dx, dy, dz];
    lastT = vz[3];

    if (!depthBuf || depthBuf.length < count) {
        depthBuf = new Int32Array(count);
        countsBuf = new Uint32Array(65536);
        startsBuf = new Uint32Array(65536);
    }

    let minD = Infinity;
    let maxD = -Infinity;
    const m0 = vz[0], m1 = vz[1], m2 = vz[2], m3 = vz[3];
    for (let i = 0; i < count; i++) {
        const j = i * 3;
        const d = m0 * positions[j] + m1 * positions[j + 1] + m2 * positions[j + 2] + m3;
        const q = (d * 4096) | 0;
        depthBuf[i] = q;
        if (q < minD) minD = q;
        if (q > maxD) maxD = q;
    }

    const span = maxD - minD;
    if (span <= 0) return;
    const invSpan = 65535.0 / span;

    countsBuf.fill(0);
    for (let i = 0; i < count; i++) {
        let bin = ((depthBuf[i] - minD) * invSpan) | 0;
        if (bin < 0) bin = 0;
        else if (bin > 65535) bin = 65535;
        depthBuf[i] = bin;
        countsBuf[bin]++;
    }

    startsBuf[0] = 0;
    for (let b = 1; b < 65536; b++) {
        startsBuf[b] = startsBuf[b - 1] + countsBuf[b - 1];
    }

    // Front-to-back order (smallest z first) for ONE_MINUS_DST_ALPHA blending
    const order = new Float32Array(count);
    for (let i = 0; i < count; i++) {
        const bin = depthBuf[i];
        order[startsBuf[bin]++] = i;
    }
    self.postMessage({ order }, [order.buffer]);
}

function flushSort() {
    if (sorting || !pendingViewZ) return;
    sorting = true;
    const vz = pendingViewZ;
    pendingViewZ = null;
    try {
        runSort(vz);
    } finally {
        setTimeout(() => {
            sorting = false;
            if (pendingViewZ) flushSort();
        }, 0);
    }
}

self.onmessage = (e) => {
    const d = e.data;
    if (d.type === "init") {
        positions = new Float32Array(d.positions);
        count = d.count | 0;
        lastDir = [0, 0, 0];
        lastT = 1e9;
    } else if (d.type === "sort") {
        pendingViewZ = d.viewZ;
        flushSort();
    }
};
`;
}

function buildOpenCVOrbitView(yawDeg, pitchDeg, zoomPct, pivot, panX = 0, panY = 0) {
    // Zero-jump invariant 3D orbit around arbitrary world pivot P = (px, py, pz):
    //   R = R_y(-yaw) * R_x(-pitch)  (columns are camera basis: right, down, forward)
    //   baseOffset = -P = (-px, -py, -pz)
    //   camPos = P + R * (baseOffset / zoomScale) + panWorldOffset
    // At (yaw=0, pitch=0, zoom=0, pan=0): R = I and camPos = (0, 0, 0) for ANY pivot P (zero jump!).
    // For any (yaw, pitch, zoom) with pan=0: P_cam = R^T*(P - camPos) = P / zoomScale,
    // so (x/z, y/z) = (px/pz, py/pz) — the clicked 3D point stays locked on screen!
    const px = typeof pivot === "number" ? 0.0 : (Number(pivot && pivot.x) || 0.0);
    const py = typeof pivot === "number" ? 0.0 : (Number(pivot && pivot.y) || 0.0);
    const pz = typeof pivot === "number" ? Math.max(0.5, pivot) : Math.max(0.5, Number(pivot && pivot.z) || 4.0);

    const yawRad = (yawDeg * Math.PI) / 180.0;
    const pitchRad = (pitchDeg * Math.PI) / 180.0;
    const zoomScale = zoomPct >= 0
        ? 1.0 + zoomPct / 50.0
        : 1.0 / (1.0 - zoomPct / 50.0);
    const distScale = 1.0 / zoomScale;

    const cy = Math.cos(yawRad), sy = Math.sin(yawRad);
    const cp = Math.cos(pitchRad), sp = Math.sin(pitchRad);

    // R = R_y(-yaw) * R_x(-pitch)
    // Column 0 (camera right)
    const rx = cy;
    const ry = 0.0;
    const rz = sy;
    // Column 1 (camera down; OpenCV +Y is down, so camera up = -down)
    const dx = sy * sp;
    const dy = cp;
    const dz = -cy * sp;
    // Column 2 (camera forward; +Z into scene)
    const fx = -sy * cp;
    const fy = sp;
    const fz = cy * cp;

    // baseOffset * distScale = (-px, -py, -pz) * distScale
    const bx = -px * distScale;
    const by = -py * distScale;
    const bz = -pz * distScale;

    // camPos = P + R * (baseOffset * distScale)
    let cx = px + rx * bx + dx * by + fx * bz;
    let cyPos = py + ry * bx + dy * by + fy * bz;
    let cz = pz + rz * bx + dz * by + fz * bz;

    // Horizontal & vertical camera shift (pan) in camera right / up (-down) plane
    const pivotDist = Math.max(0.5, Math.hypot(px, py, pz) * distScale);
    const panScale = pivotDist * 0.65;
    const pRight = panScale * ((Number(panX) || 0.0) / 100.0);
    const pUp = panScale * ((Number(panY) || 0.0) / 100.0);
    // +panX shifts camera right (+right); +panY shifts camera up (-down)
    cx += rx * pRight - dx * pUp;
    cyPos += ry * pRight - dy * pUp;
    cz += rz * pRight - dz * pUp;

    const tx = -(rx * cx + ry * cyPos + rz * cz);
    const ty = -(dx * cx + dy * cyPos + dz * cz);
    const tz = -(fx * cx + fy * cyPos + fz * cz);

    // Column-major 4x4 world-to-camera matrix
    return new Float32Array([
        rx, dx, fx, 0.0,
        ry, dy, fy, 0.0,
        rz, dz, fz, 0.0,
        tx, ty, tz, 1.0,
    ]);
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

class GaussianSplatRenderer {
    constructor(canvas, onSortReady) {
        this.canvas = canvas;
        this.onSortReady = onSortReady;
        this.gl = null;
        this.extInst = null;
        this.program = null;
        this.uniforms = {};
        this.attribs = {};
        this.quadBuf = null;
        this.indexBuf = null;
        this.tex0 = null;
        this.tex1 = null;
        this.tex2 = null;
        this.texCol = null;
        this.texW = 1024;
        this.texH = 1;
        this.count = 0;
        this.srcW = 1024;
        this.srcH = 1024;
        this.srcFx = 1000;
        this.pivotZ = 6.0;
        this.customPivot = null; // {x, y, z} or null (= default (0,0,pivotZ))
        this.pickSamples = null; // Float32Array(n*4): x, y, z, opacity
        this.pickCount = 0;
        this.positions = null; // Float32Array(count*3) for fast depth percentile range
        this.worker = null;
        this.workerUrl = null;
        this.supported = true;
        this.ready = false;
    }

    _ensureContext() {
        if (this.gl) return true;
        const gl = this.canvas.getContext("webgl", {
            alpha: true,
            antialias: false,
            depth: false,
            premultipliedAlpha: true,
            preserveDrawingBuffer: true,
        }) || this.canvas.getContext("experimental-webgl", {
            alpha: true,
            antialias: false,
            depth: false,
            premultipliedAlpha: true,
            preserveDrawingBuffer: true,
        });
        if (!gl) {
            this.supported = false;
            return false;
        }
        const extInst = gl.getExtension("ANGLE_instanced_arrays");
        const extFloat = gl.getExtension("OES_texture_float");
        const vTexUnits = gl.getParameter(gl.MAX_VERTEX_TEXTURE_IMAGE_UNITS) || 0;
        if (!extInst || !extFloat || vTexUnits < 4) {
            console.warn("[CameraAdjust/3DGS] Missing WebGL 1.0 extensions:", {
                ANGLE_instanced_arrays: !!extInst,
                OES_texture_float: !!extFloat,
                MAX_VERTEX_TEXTURE_IMAGE_UNITS: vTexUnits,
            });
            this.supported = false;
            return false;
        }
        this.gl = gl;
        this.extInst = extInst;
        this.program = createProgram(gl, SPLAT_VERTEX_SHADER, SPLAT_FRAGMENT_SHADER);
        gl.useProgram(this.program);

        const uNames = ["u_tex0", "u_tex1", "u_tex2", "u_texCol", "u_texW", "u_texH", "u_view", "u_proj", "u_viewport", "u_focal", "u_depthMode", "u_invZNear", "u_invZFar"];
        for (const n of uNames) this.uniforms[n] = gl.getUniformLocation(this.program, n);
        this.attribs.quadPos = gl.getAttribLocation(this.program, "a_quadPos");
        this.attribs.index = gl.getAttribLocation(this.program, "a_index");

        this.quadBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, 2, 2, -2, 2]), gl.STATIC_DRAW);

        this.indexBuf = gl.createBuffer();
        return true;
    }

    _makeTex(unit, width, height, type, data) {
        const gl = this.gl;
        const tex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, type, data);
        return tex;
    }

    load(arrayBuffer, meta) {
        this.disposeResources();
        if (!this._ensureContext()) return false;
        const gl = this.gl;

        const rowLength = 32;
        const count = Math.floor(arrayBuffer.byteLength / rowLength);
        if (count <= 0) return false;

        this.count = count;
        this.srcW = Number(meta.splat_width || meta.width || 1024);
        this.srcH = Number(meta.splat_height || meta.height || 1024);
        this.srcFx = Number(meta.splat_focal_px || this.srcW);
        this.pivotZ = Math.max(0.5, Number(meta.splat_pivot_z || 4.0));
        this.customPivot = null;

        const texW = 1024;
        const texH = Math.max(1, Math.ceil(count / texW));
        this.texW = texW;
        this.texH = texH;
        const texPixels = texW * texH;

        const fBuf = new Float32Array(arrayBuffer);
        const uBuf = new Uint8Array(arrayBuffer);

        const d0 = new Float32Array(texPixels * 4);
        const d1 = new Float32Array(texPixels * 4);
        const d2 = new Float32Array(texPixels * 4);
        const col = new Uint8Array(texPixels * 4);
        const positions = new Float32Array(count * 3);
        this.positions = positions;
        const initZ = new Float32Array(count);

        for (let i = 0; i < count; i++) {
            const fOff = i * 8;
            const uOff = i * 32;
            const px = fBuf[fOff];
            const py = fBuf[fOff + 1];
            const pz = fBuf[fOff + 2];
            positions[i * 3] = px;
            positions[i * 3 + 1] = py;
            positions[i * 3 + 2] = pz;
            initZ[i] = pz;

            const sx = fBuf[fOff + 3];
            const sy = fBuf[fOff + 4];
            const sz = fBuf[fOff + 5];

            const rw = (uBuf[uOff + 28] - 128) / 128.0;
            const rx = (uBuf[uOff + 29] - 128) / 128.0;
            const ry = (uBuf[uOff + 30] - 128) / 128.0;
            const rz = (uBuf[uOff + 31] - 128) / 128.0;

            // Columns of rotation matrix R scaled by (sx, sy, sz): M = R * S
            const m00 = (1.0 - 2.0 * (ry * ry + rz * rz)) * sx;
            const m10 = (2.0 * (rx * ry + rw * rz)) * sx;
            const m20 = (2.0 * (rx * rz - rw * ry)) * sx;

            const m01 = (2.0 * (rx * ry - rw * rz)) * sy;
            const m11 = (1.0 - 2.0 * (rx * rx + rz * rz)) * sy;
            const m21 = (2.0 * (ry * rz + rw * rx)) * sy;

            const m02 = (2.0 * (rx * rz + rw * ry)) * sz;
            const m12 = (2.0 * (ry * rz - rw * rx)) * sz;
            const m22 = (1.0 - 2.0 * (rx * rx + ry * ry)) * sz;

            const c00 = m00 * m00 + m01 * m01 + m02 * m02;
            const c01 = m00 * m10 + m01 * m11 + m02 * m12;
            const c02 = m00 * m20 + m01 * m21 + m02 * m22;
            const c11 = m10 * m10 + m11 * m11 + m12 * m12;
            const c12 = m10 * m20 + m11 * m21 + m12 * m22;
            const c22 = m20 * m20 + m21 * m21 + m22 * m22;

            const o4 = i * 4;
            d0[o4] = px; d0[o4 + 1] = py; d0[o4 + 2] = pz; d0[o4 + 3] = c00;
            d1[o4] = c01; d1[o4 + 1] = c02; d1[o4 + 2] = c11; d1[o4 + 3] = c12;
            d2[o4] = c22;

            col[o4] = uBuf[uOff + 24];
            col[o4 + 1] = uBuf[uOff + 25];
            col[o4 + 2] = uBuf[uOff + 26];
            col[o4 + 3] = uBuf[uOff + 27];
        }

        // Build lightweight sampled visible splat array (~60k max) for <2 ms click-to-pivot picking
        const maxPick = 60000;
        const stride = Math.max(1, Math.floor(count / maxPick));
        const tmpPick = [];
        for (let i = 0; i < count && tmpPick.length < maxPick * 4; i += stride) {
            const o4 = i * 4;
            const a = col[o4 + 3] / 255.0;
            const pz = d0[o4 + 2];
            if (a > 0.15 && pz > 0.1) {
                tmpPick.push(d0[o4], d0[o4 + 1], pz, a);
            }
        }
        this.pickSamples = new Float32Array(tmpPick);
        this.pickCount = Math.floor(tmpPick.length / 4);

        this.tex0 = this._makeTex(0, texW, texH, gl.FLOAT, d0);
        this.tex1 = this._makeTex(1, texW, texH, gl.FLOAT, d1);
        this.tex2 = this._makeTex(2, texW, texH, gl.FLOAT, d2);
        this.texCol = this._makeTex(3, texW, texH, gl.UNSIGNED_BYTE, col);

        // Initial front-to-back sort synchronously so the very first frame at yaw=0 is crisp
        const initIdx = new Int32Array(count);
        for (let i = 0; i < count; i++) initIdx[i] = i;
        // Fast 16-bit counting sort by z on main thread (takes ~6 ms once)
        let minZ = Infinity, maxZ = -Infinity;
        for (let i = 0; i < count; i++) {
            const z = initZ[i];
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
        }
        const order = new Float32Array(count);
        if (maxZ > minZ) {
            const counts = new Uint32Array(65536);
            const starts = new Uint32Array(65536);
            const inv = 65535.0 / (maxZ - minZ);
            for (let i = 0; i < count; i++) {
                let b = ((initZ[i] - minZ) * inv) | 0;
                if (b < 0) b = 0;
                else if (b > 65535) b = 65535;
                initIdx[i] = b;
                counts[b]++;
            }
            for (let b = 1; b < 65536; b++) starts[b] = starts[b - 1] + counts[b - 1];
            for (let i = 0; i < count; i++) order[starts[initIdx[i]]++] = i;
        } else {
            for (let i = 0; i < count; i++) order[i] = i;
        }

        gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuf);
        gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);

        // Start inline Blob Web Worker for async 60 FPS depth sorting
        this.workerUrl = URL.createObjectURL(new Blob([createSplatSortWorkerSource()], { type: "application/javascript" }));
        this.worker = new Worker(this.workerUrl);
        this.worker.onmessage = (ev) => {
            if (!this.gl || !this.indexBuf || !this.ready) return;
            const sorted = ev.data && ev.data.order;
            if (!sorted || sorted.length !== this.count) return;
            this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.indexBuf);
            this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, sorted);
            if (this.onSortReady) this.onSortReady();
        };
        this.worker.postMessage({ type: "init", positions: positions.buffer, count }, [positions.buffer]);

        this.ready = true;
        return true;
    }

    getActivePivot() {
        return this.customPivot || { x: 0.0, y: 0.0, z: this.pivotZ };
    }

    project3DToScreen(pt, yawDeg, pitchDeg, zoomPct, panX = 0, panY = 0) {
        if (!this.ready || !pt) return { u: 0.5, v: 0.5, visible: false };
        const view = buildOpenCVOrbitView(yawDeg, pitchDeg, zoomPct, this.getActivePivot(), panX, panY);
        const x = Number(pt.x) || 0, y = Number(pt.y) || 0, z = Number(pt.z) || 0;
        const cx = view[0] * x + view[4] * y + view[8] * z + view[12];
        const cy = view[1] * x + view[5] * y + view[9] * z + view[13];
        const cz = view[2] * x + view[6] * y + view[10] * z + view[14];
        if (cz <= 0.1) return { u: 0.5, v: 0.5, visible: false };
        const u = 0.5 + (this.srcFx * cx / cz) / Math.max(this.srcW, 1.0);
        const v = 0.5 + (this.srcFx * cy / cz) / Math.max(this.srcH, 1.0);
        return { u, v, visible: u >= -0.05 && u <= 1.05 && v >= -0.05 && v <= 1.05 };
    }

    pick3DPoint(normU, normV, yawDeg, pitchDeg, zoomPct, panX = 0, panY = 0) {
        if (!this.ready || !this.pickSamples || this.pickCount === 0) return null;
        const view = buildOpenCVOrbitView(yawDeg, pitchDeg, zoomPct, this.getActivePivot(), panX, panY);
        const v0 = view[0], v4 = view[4], v8 = view[8], v12 = view[12];
        const v1 = view[1], v5 = view[5], v9 = view[9], v13 = view[13];
        const v2 = view[2], v6 = view[6], v10 = view[10], v14 = view[14];
        const fx = this.srcFx;
        const invW = 1.0 / Math.max(this.srcW, 1.0);
        const invH = 1.0 / Math.max(this.srcH, 1.0);
        const ps = this.pickSamples;
        const n = this.pickCount;

        const searchRadius = (rad) => {
            const r2 = rad * rad;
            const hits = [];
            for (let i = 0; i < n; i++) {
                const j = i * 4;
                const wx = ps[j], wy = ps[j + 1], wz = ps[j + 2];
                const cz = v2 * wx + v6 * wy + v10 * wz + v14;
                if (cz <= 0.1) continue;
                const cx = v0 * wx + v4 * wy + v8 * wz + v12;
                const cy = v1 * wx + v5 * wy + v9 * wz + v13;
                const du = (0.5 + (fx * cx / cz) * invW) - normU;
                const dv = (0.5 + (fx * cy / cz) * invH) - normV;
                if (du * du + dv * dv <= r2) {
                    hits.push({ cz, x: wx, y: wy, z: wz });
                }
            }
            return hits;
        };

        let hits = searchRadius(0.04);
        if (hits.length < 4) hits = searchRadius(0.08);
        if (hits.length === 0) return null;
        hits.sort((a, b) => a.cz - b.cz);
        // 25th percentile closest depth: robust against stray floaters while landing on clicked surface
        const pickIdx = Math.min(hits.length - 1, Math.floor(hits.length * 0.25));
        const h = hits[pickIdx];
        return { x: h.x, y: h.y, z: h.z };
    }

    computeVisibleInvZRange(view) {
        if (!this.positions || this.count <= 0) {
            return { invZNear: 1.0, invZFar: 0.05 };
        }
        const stride = Math.max(1, Math.floor(this.count / 4096));
        const vals = [];
        const m2 = view[2], m6 = view[6], m10 = view[10], m14 = view[14];
        for (let i = 0; i < this.count; i += stride) {
            const j = i * 3;
            const cz = m2 * this.positions[j] + m6 * this.positions[j + 1] + m10 * this.positions[j + 2] + m14;
            if (cz > 0.05 && Number.isFinite(cz)) {
                vals.push(1.0 / cz);
            }
        }
        if (vals.length < 16) {
            return { invZNear: 1.0, invZFar: 0.05 };
        }
        vals.sort((a, b) => a - b);
        const iLo = Math.min(vals.length - 1, Math.floor(vals.length * 0.02));
        const iHi = Math.min(vals.length - 1, Math.floor(vals.length * 0.98));
        const invZFar = vals[iLo];
        const invZNear = Math.max(invZFar + 1e-4, vals[iHi]);
        return { invZNear, invZFar };
    }

    render(targetW, targetH, yawDeg, pitchDeg, zoomPct, fillViewport, panX = 0, panY = 0, depthMode = false) {
        if (!this.ready || !this.gl || !this.program) return;
        const gl = this.gl;
        const w = Math.max(1, Math.floor(targetW));
        const h = Math.max(1, Math.floor(targetH));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }

        const scale = fillViewport
            ? w / Math.max(this.srcW, 1.0)
            : Math.min(w / Math.max(this.srcW, 1.0), h / Math.max(this.srcH, 1.0));
        const fx = this.srcFx * scale;
        const fy = this.srcFx * scale;

        const view = buildOpenCVOrbitView(yawDeg, pitchDeg, zoomPct, this.getActivePivot(), panX, panY);
        const proj = buildOpenCVProj(fx, fy, w, h);

        if (this.worker && !depthMode) {
            this.worker.postMessage({
                type: "sort",
                viewZ: [view[2], view[6], view[10], view[14]],
            });
        }

        gl.viewport(0, 0, w, h);
        gl.clearColor(0.0, 0.0, 0.0, 0.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.DEPTH_TEST);
        gl.enable(gl.BLEND);
        // Front-to-back Porter-Duff under operator
        gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
        gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);

        gl.useProgram(this.program);

        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex0); gl.uniform1i(this.uniforms.u_tex0, 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex1); gl.uniform1i(this.uniforms.u_tex1, 1);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.tex2); gl.uniform1i(this.uniforms.u_tex2, 2);
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.texCol); gl.uniform1i(this.uniforms.u_texCol, 3);

        gl.uniform1f(this.uniforms.u_texW, this.texW);
        gl.uniform1f(this.uniforms.u_texH, this.texH);
        gl.uniformMatrix4fv(this.uniforms.u_view, false, view);
        gl.uniformMatrix4fv(this.uniforms.u_proj, false, proj);
        gl.uniform2f(this.uniforms.u_viewport, w, h);
        gl.uniform2f(this.uniforms.u_focal, fx, fy);
        if (depthMode) {
            const { invZNear, invZFar } = this.computeVisibleInvZRange(view);
            gl.uniform1f(this.uniforms.u_depthMode, 1.0);
            gl.uniform1f(this.uniforms.u_invZNear, invZNear);
            gl.uniform1f(this.uniforms.u_invZFar, invZFar);
        } else {
            gl.uniform1f(this.uniforms.u_depthMode, 0.0);
            gl.uniform1f(this.uniforms.u_invZNear, 1.0);
            gl.uniform1f(this.uniforms.u_invZFar, 0.0);
        }

        gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
        gl.enableVertexAttribArray(this.attribs.quadPos);
        gl.vertexAttribPointer(this.attribs.quadPos, 2, gl.FLOAT, false, 0, 0);
        this.extInst.vertexAttribDivisorANGLE(this.attribs.quadPos, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuf);
        gl.enableVertexAttribArray(this.attribs.index);
        gl.vertexAttribPointer(this.attribs.index, 1, gl.FLOAT, false, 0, 0);
        this.extInst.vertexAttribDivisorANGLE(this.attribs.index, 1);

        this.extInst.drawArraysInstancedANGLE(gl.TRIANGLE_FAN, 0, 4, this.count);
    }

    captureDataUrl(outW, outH, yawDeg, pitchDeg, zoomPct, mime = "image/png", quality = 0.92, panX = 0, panY = 0) {
        if (!this.ready || !this.gl) return "";
        const prevW = this.canvas.width;
        const prevH = this.canvas.height;
        this.render(outW, outH, yawDeg, pitchDeg, zoomPct, true, panX, panY);
        let dataUrl = "";
        try {
            if (mime === "image/jpeg") {
                const comp = document.createElement("canvas");
                comp.width = outW;
                comp.height = outH;
                const ctx = comp.getContext("2d");
                if (ctx) {
                    ctx.fillStyle = "#000000";
                    ctx.fillRect(0, 0, outW, outH);
                    ctx.drawImage(this.canvas, 0, 0, outW, outH);
                    dataUrl = comp.toDataURL("image/jpeg", quality);
                }
            } else {
                // Keep transparent alpha=0 in empty/disoccluded regions for backend soft hole fill.
                dataUrl = this.canvas.toDataURL("image/png");
            }
        } catch (err) {
            console.warn("[CameraAdjust/3DGS] captureDataUrl failed:", err);
        }
        this.render(prevW, prevH, yawDeg, pitchDeg, zoomPct, false, panX, panY);
        return dataUrl;
    }

    captureDepthDataUrl(maxSide = 1024, yawDeg = 0, pitchDeg = 0, zoomPct = 0, panX = 0, panY = 0) {
        if (!this.ready || !this.gl) return "";
        const refW0 = this.srcW || 1024;
        const refH0 = this.srcH || 1024;
        const refScale = Math.min(1, Math.max(64, maxSide) / Math.max(refW0, refH0, 1));
        const outW = Math.max(64, Math.round(refW0 * refScale));
        const outH = Math.max(64, Math.round(refH0 * refScale));
        const prevW = this.canvas.width;
        const prevH = this.canvas.height;
        this.render(outW, outH, yawDeg, pitchDeg, zoomPct, true, panX, panY, true);
        let dataUrl = "";
        try {
            // Transparent RGBA PNG: RGB = inverse depth (near=1 white, far=0 black), A = splat coverage.
            dataUrl = this.canvas.toDataURL("image/png");
        } catch (err) {
            console.warn("[CameraAdjust/3DGS] captureDepthDataUrl failed:", err);
        }
        this.render(prevW, prevH, yawDeg, pitchDeg, zoomPct, false, panX, panY, false);
        return dataUrl;
    }

    disposeResources() {
        this.ready = false;
        if (this.worker) {
            try { this.worker.terminate(); } catch {}
            this.worker = null;
        }
        if (this.workerUrl) {
            try { URL.revokeObjectURL(this.workerUrl); } catch {}
            this.workerUrl = null;
        }
        if (this.gl) {
            const gl = this.gl;
            for (const k of ["tex0", "tex1", "tex2", "texCol"]) {
                if (this[k]) {
                    try { gl.deleteTexture(this[k]); } catch {}
                    this[k] = null;
                }
            }
        }
        this.pickSamples = null;
        this.pickCount = 0;
        this.positions = null;
        this.customPivot = null;
        this.count = 0;
    }

    dispose() {
        this.disposeResources();
        if (this.gl) {
            const gl = this.gl;
            if (this.quadBuf) { try { gl.deleteBuffer(this.quadBuf); } catch {} this.quadBuf = null; }
            if (this.indexBuf) { try { gl.deleteBuffer(this.indexBuf); } catch {} this.indexBuf = null; }
            if (this.program) { try { gl.deleteProgram(this.program); } catch {} this.program = null; }
            try {
                const lose = gl.getExtension("WEBGL_lose_context");
                if (lose) lose.loseContext();
            } catch {}
            this.gl = null;
            this.extInst = null;
        }
    }
}

function createCameraAdjustWidget(node) {
    const styleId = "camera-adjust-styles-v4-live";
    if (!document.getElementById(styleId)) {
        const styleEl = document.createElement("style");
        styleEl.id = styleId;
        styleEl.textContent = `
            .ca-root {
                display: flex;
                flex-direction: column;
                gap: 7px;
                padding: 8px;
                background: #14171d;
                border: 1px solid #2b303c;
                border-radius: 8px;
                color: #e5e7eb;
                font-family: Inter, system-ui, -apple-system, sans-serif;
                font-size: 11px;
                box-sizing: border-box;
                width: 100%;
                height: 100%;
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
            .ca-badge.depth3d {
                background: rgba(56, 189, 248, 0.15);
                color: #38bdf8;
                border-color: rgba(56, 189, 248, 0.4);
            }
            .ca-badge.mode25d {
                background: rgba(148, 163, 184, 0.12);
                color: #cbd5e1;
                border-color: rgba(148, 163, 184, 0.3);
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
            .ca-hint {
                font-size: 9.5px;
                color: #6b7280;
            }
            .ca-viewport {
                position: relative;
                width: 100%;
                flex: 1 1 210px;
                min-height: 190px;
                background: #0e1015;
                border: 1px solid #262b36;
                border-radius: 6px;
                overflow: hidden;
                cursor: grab;
            }
            .ca-viewport:active { cursor: grabbing; }
            .ca-gl-canvas {
                display: block;
                width: 100%;
                height: 100%;
            }
            .ca-splat-canvas {
                position: absolute;
                left: 50%;
                top: 50%;
                transform: translate(-50%, -50%);
                display: none;
                background: #0b0d12;
                border: 1px solid rgba(148, 163, 184, 0.35);
                box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.5);
                box-sizing: border-box;
            }
            .ca-splat-toggle {
                border: 1px solid #38bdf8;
                border-radius: 999px;
                padding: 1px 7px;
                font-size: 9.5px;
                font-weight: 700;
                background: rgba(56, 189, 248, 0.14);
                color: #7dd3fc;
                cursor: pointer;
            }
            .ca-splat-toggle.depth {
                border-color: #4b5563;
                background: rgba(148, 163, 184, 0.12);
                color: #cbd5e1;
            }
            .ca-splat-toggle.pending {
                border-color: rgba(245, 158, 11, 0.55);
                background: rgba(245, 158, 11, 0.14);
                color: #fbbf24;
            }
            .ca-splat-toggle:disabled { opacity: 0.55; cursor: default; }
            .ca-gizmo-canvas {
                position: absolute;
                z-index: 4;
                top: 8px;
                right: 8px;
                width: 78px;
                height: 78px;
                pointer-events: none;
            }
            .ca-live-img {
                position: absolute;
                z-index: 2;
                inset: 0;
                width: 100%;
                height: 100%;
                object-fit: contain;
                background: #12141a;
                display: none;
                pointer-events: none;
            }
            .ca-live-pill {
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
                border: 1px solid rgba(255, 255, 255, 0.14);
                color: #e5e7eb;
                pointer-events: none;
                z-index: 3;
            }
            .ca-live-pill.rendering { color: #fbbf24; border-color: rgba(245, 158, 11, 0.45); }
            .ca-live-pill.ready { color: #86efac; border-color: rgba(46, 204, 113, 0.5); }
            .ca-live-pill.error { color: #fca5a5; border-color: rgba(239, 68, 68, 0.5); }
            .ca-spinner {
                width: 9px;
                height: 9px;
                border-radius: 50%;
                border: 1.5px solid rgba(251, 191, 36, 0.35);
                border-top-color: #fbbf24;
                animation: ca-spin 0.8s linear infinite;
            }
            @keyframes ca-spin { to { transform: rotate(360deg); } }
            .ca-live-controls {
                display: none;
                align-items: center;
                gap: 6px;
                flex-wrap: wrap;
            }
            .ca-live-controls.visible { display: flex; }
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
            .ca-chip.pinned {
                background: rgba(46, 204, 113, 0.22);
                border-color: rgba(46, 204, 113, 0.7);
                color: #86efac;
            }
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
                width: 100%;
                box-sizing: border-box;
                background: #111318;
                border: 1px solid #262b36;
                border-radius: 5px;
                padding: 5px 7px;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                font-size: 10px;
                line-height: 1.35;
                color: #d1d5db;
                min-height: 54px;
                max-height: 480px;
                flex: 0 0 auto;
                overflow-y: auto;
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
            .ca-actions {
                display: grid;
                grid-template-columns: 1.15fr 1fr 0.72fr;
                gap: 6px;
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
                <span class="ca-badge mode25d" data-role="depth-badge">2.5D</span>
                <button class="ca-splat-toggle depth" type="button" data-role="splat-toggle" title="Toggle between Apple SHARP 3DGS viewer and 2.5D Depth fallback" style="display:none">2.5D</button>
                <span class="ca-badge zone" data-role="zone-badge">Center</span>
                <select class="ca-draft-select" data-role="draft-orientation" title="Draft orientation of the main subject (from the local VLM). Change it if the detected view is wrong." style="display:none"></select>
            </div>
            <span class="ca-hint">Drag: orbit · Right-drag: pan · Shift+click: anchor · Scroll: zoom</span>
        </div>
        <div class="ca-viewport" data-role="viewport">
            <canvas class="ca-gl-canvas" data-role="gl"></canvas>
            <canvas class="ca-gl-canvas ca-splat-canvas" data-role="splat-gl"></canvas>
            <canvas class="ca-gizmo-canvas" width="96" height="96" data-role="gizmo"></canvas>
            <div class="ca-anchor-dot" data-role="anchor-dot"></div>
            <img class="ca-live-img" data-role="live-img" alt="" draggable="false">
            <div class="ca-live-pill" data-role="live-pill"></div>
            <div class="ca-empty" data-role="empty">Run workflow to pause &amp; adjust camera angle</div>
        </div>
        <div class="ca-live-controls" data-role="live-controls">
            <button class="ca-chip render" type="button" data-role="render-preview" title="Render one fast placeholder for the current camera and prompt">Render Preview</button>
            <button class="ca-chip" type="button" data-role="auto-toggle" title="Auto: render a live preview after releasing the mouse or slider">Auto</button>
            <button class="ca-chip view" type="button" data-role="view-toggle" style="display:none">3D Draft</button>
            <button class="ca-chip" type="button" data-role="anchor-btn" title="Click to enter Anchor mode, then click the subject to set the 3D orbit pivot (or Shift+Left-Click anytime)">Anchor</button>
            <button class="ca-chip" type="button" data-role="ref3d-toggle" title="Use hole-filled 3DGS render as image1 + VAE init-latent (draft becomes image2 identity ref; auto-disabled past ±85° yaw)" style="display:none">3D Ref: On</button>
            <button class="ca-chip pin" type="button" data-role="pin-base" title="Pin the current live preview as the base: further previews use the draft (image1) + this view (image2)">Pin as Base</button>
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
            <div class="ca-slider-row muted" data-role="denoise-row" title="How strongly Krea 2 re-renders the 3DGS view (0.60–0.66 = tighter geometry lock, 0.78–0.85 = more creative)">
                <span class="ca-slider-label">3D Denoise</span>
                <input class="ca-slider" type="range" min="0.45" max="1.00" step="0.02" value="0.70" data-role="denoise">
                <span class="ca-slider-val" data-role="denoise-val">0.70</span>
            </div>
            <div class="ca-slider-row muted" data-role="depth-row">
                <span class="ca-slider-label">3D Depth</span>
                <input class="ca-slider" type="range" min="0" max="1" step="0.02" value="0.35" data-role="depth">
                <span class="ca-slider-val" data-role="depth-val">0.35</span>
            </div>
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
    const depthBadge = q("depth-badge");
    const zoneBadge = q("zone-badge");
    const viewport = q("viewport");
    const glCanvas = q("gl");
    const splatCanvas = q("splat-gl");
    const splatToggleBtn = q("splat-toggle");
    const gizmoCanvas = q("gizmo");
    const anchorDot = q("anchor-dot");
    const emptyMsg = q("empty");
    const yawInput = q("yaw");
    const pitchInput = q("pitch");
    const zoomInput = q("zoom");
    const depthInput = q("depth");
    const depthRow = q("depth-row");
    const yawVal = q("yaw-val");
    const pitchVal = q("pitch-val");
    const zoomVal = q("zoom-val");
    const depthVal = q("depth-val");
    const promptBox = q("prompt");
    const playBtn = q("play");
    const skipBtn = q("skip");
    const resetBtn = q("reset");
    const liveImg = q("live-img");
    const livePill = q("live-pill");
    const liveControls = q("live-controls");
    const renderPreviewBtn = q("render-preview");
    const autoToggleBtn = q("auto-toggle");
    const viewToggleBtn = q("view-toggle");
    const pinBaseBtn = q("pin-base");
    const ref3dToggleBtn = q("ref3d-toggle");
    const anchorBtn = q("anchor-btn");
    const panXInput = q("pan-x");
    const panYInput = q("pan-y");
    const panXVal = q("pan-x-val");
    const panYVal = q("pan-y-val");
    const denoiseRow = q("denoise-row");
    const denoiseInput = q("denoise");
    const denoiseVal = q("denoise-val");
    const draftSelect = q("draft-orientation");

    const state = {
        waiting: false,
        hasImage: false,
        hasDepth: false,
        depthSource: "off",
        imgW: 512,
        imgH: 512,
        yaw: 0,
        pitch: 0,
        zoom: 0,
        panX: 0,
        panY: 0,
        preview3dDenoise: 0.70,
        pickingAnchor: false,
        hasCustomAnchor: false,
        depthStrength: 0.35,
        anchorX: 0.5,
        anchorY: 0.5,
        pivotDepth: 0.5,
        promptStyle: "Universal Edit (Preserve Scene)",
        scenePrompt: "",
        promptManuallyEdited: false,
        submitting: false,
        cached: false, // True after Play/Resume while the 3DGS/2.5D scene stays live for multi-angle Pass 2
        // Option 3 live preview
        canLivePreview: false,
        liveMode: "Auto on Release",
        autoLive: true,
        previewSize: 384,
        previewSteps: 3,
        live: null,
        liveView: "draft",
        liveRendering: false,
        liveError: "",
        liveReqSeq: 0,
        liveActiveReq: null,
        liveInteracting: false,
        // VLM scene card + manual draft orientation
        sceneCard: null,
        vlmStatus: "off",
        draftOrientation: null, // null = use scene card; "relative" = no VLM; or one of 8 labels
        // Orbit from current live preview + Pin as Base
        previewMesh: null, // latest live preview {yaw, pitch, zoom, hasDepth, aspectW, aspectH}
        pinned: false,
        pinnedMesh: null, // pinned live preview snapshot
        compareDraft: false,
        // Option 4: Apple SHARP 3DGS
        preview3dMode: "3DGS (SHARP)",
        splatStatus: "off", // off | pending | loading | ready | error
        splatReady: false,
        splatCount: 0,
        splatMeta: null,
        sharpTimeS: 0,
        sharpVramGb: 0,
        sharpDtype: "",
        sharpError: "",
        use3dgs: true,
        use3dRef: true,
        splatFetchSeq: 0,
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

    // -----------------------------------------------------------------------
    // Initialize WebGL 1.0 renderer
    // -----------------------------------------------------------------------
    let gl = null;
    let program = null;
    let indexCount = 0;
    let colorTex = null;
    let depthTex = null;
    let previewColorTex = null;
    let previewDepthTex = null;
    let pinnedColorTex = null;
    let pinnedDepthTex = null;
    let uniforms = {};

    function initWebGL() {
        gl = glCanvas.getContext("webgl", {
            antialias: true,
            preserveDrawingBuffer: true,
            alpha: false,
        }) || glCanvas.getContext("experimental-webgl", {
            antialias: true,
            preserveDrawingBuffer: true,
            alpha: false,
        });

        if (!gl) {
            emptyMsg.textContent = "WebGL unavailable in this browser";
            return false;
        }

        program = createProgram(gl, VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC);
        gl.useProgram(program);

        // Build subdivided 160x160 grid mesh (25,921 vertices -> fits Uint16Array)
        const cols = GRID_SEGMENTS;
        const rows = GRID_SEGMENTS;
        const uvs = new Float32Array((cols + 1) * (rows + 1) * 2);
        let ptr = 0;
        for (let r = 0; r <= rows; r++) {
            const v = r / rows;
            for (let c = 0; c <= cols; c++) {
                uvs[ptr++] = c / cols;
                uvs[ptr++] = v;
            }
        }

        const indices = new Uint16Array(cols * rows * 6);
        let iptr = 0;
        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const i0 = r * (cols + 1) + c;
                const i1 = i0 + 1;
                const i2 = i0 + (cols + 1);
                const i3 = i2 + 1;
                indices[iptr++] = i0;
                indices[iptr++] = i2;
                indices[iptr++] = i1;
                indices[iptr++] = i1;
                indices[iptr++] = i2;
                indices[iptr++] = i3;
            }
        }
        indexCount = indices.length;

        const uvBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
        gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

        const aUv = gl.getAttribLocation(program, "a_uv");
        gl.enableVertexAttribArray(aUv);
        gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 0, 0);

        const idxBuf = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

        const makeTex = () => {
            const tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 128, 255]));
            return tex;
        };

        colorTex = makeTex();
        depthTex = makeTex();
        previewColorTex = makeTex();
        previewDepthTex = makeTex();
        pinnedColorTex = makeTex();
        pinnedDepthTex = makeTex();

        uniforms = {
            u_mvp: gl.getUniformLocation(program, "u_mvp"),
            u_colorTex: gl.getUniformLocation(program, "u_colorTex"),
            u_depthTex: gl.getUniformLocation(program, "u_depthTex"),
            u_hasImage: gl.getUniformLocation(program, "u_hasImage"),
            u_hasDepth: gl.getUniformLocation(program, "u_hasDepth"),
            u_depthStrength: gl.getUniformLocation(program, "u_depthStrength"),
            u_pivotDepth: gl.getUniformLocation(program, "u_pivotDepth"),
            u_planeW: gl.getUniformLocation(program, "u_planeW"),
            u_planeH: gl.getUniformLocation(program, "u_planeH"),
            u_anchor: gl.getUniformLocation(program, "u_anchor"),
            u_texelSize: gl.getUniformLocation(program, "u_texelSize"),
        };

        gl.enable(gl.DEPTH_TEST);
        gl.disable(gl.CULL_FACE);
        gl.clearColor(0.07, 0.08, 0.10, 1.0);
        return true;
    }

    initWebGL();

    const REF3D_MAX_YAW_DEG = 85.0;
    const DEFAULT_PREVIEW_3D_DENOISE = 0.70;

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

    function layoutAndRenderSplat() {
        // Use unscaled clientWidth/clientHeight so ComfyUI LiteGraph CSS zoom never shifts or overflows the frame.
        const viewW = Math.max(120, viewport.clientWidth || viewport.offsetWidth || 240);
        const viewH = Math.max(120, viewport.clientHeight || viewport.offsetHeight || 200);
        const draftW = splatRenderer.srcW || state.imgW || 1;
        const draftH = splatRenderer.srcH || state.imgH || 1;
        const fit = computeFittedDraftRect(viewW, viewH, draftW, draftH);
        splatCanvas.style.width = fit.width + "px";
        splatCanvas.style.height = fit.height + "px";
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        splatRenderer.render(
            Math.max(64, Math.round(fit.width * dpr)),
            Math.max(64, Math.round(fit.height * dpr)),
            state.yaw,
            state.pitch,
            state.zoom,
            false,
            state.panX,
            state.panY
        );
        if (state.hasCustomAnchor && splatRenderer.customPivot) {
            const p = splatRenderer.project3DToScreen(
                splatRenderer.customPivot,
                state.yaw, state.pitch, state.zoom, state.panX, state.panY
            );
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

    function want3dRefForYaw(yawDeg) {
        return Boolean(usingSplatNow() && state.use3dRef && Math.abs(yawDeg) <= REF3D_MAX_YAW_DEG && !state.pinned);
    }

    const splatRenderer = new GaussianSplatRenderer(splatCanvas, () => {
        if (usingSplatNow()) {
            layoutAndRenderSplat();
        }
    });

    function usingSplatNow() {
        return Boolean(state.use3dgs && state.splatReady && splatRenderer.ready && !state.pinned);
    }

    function updateSplatChrome() {
        if (!splatToggleBtn) return;
        const show = state.splatStatus !== "off" || state.splatReady;
        splatToggleBtn.style.display = show ? "" : "none";
        if (state.splatStatus === "pending" || state.splatStatus === "loading") {
            splatToggleBtn.className = "ca-splat-toggle pending";
            splatToggleBtn.textContent = "SHARP...";
            splatToggleBtn.title = "Building 3D Gaussian Splatting scene with Apple SHARP...";
            splatToggleBtn.disabled = true;
        } else if (state.splatStatus === "error") {
            splatToggleBtn.className = "ca-splat-toggle depth";
            splatToggleBtn.textContent = "2.5D (fallback)";
            splatToggleBtn.title = state.sharpError ? ("SHARP failed: " + state.sharpError) : "SHARP unavailable; using 2.5D Depth.";
            splatToggleBtn.disabled = true;
        } else if (state.splatReady) {
            splatToggleBtn.disabled = false;
            if (state.use3dgs) {
                splatToggleBtn.className = "ca-splat-toggle";
                splatToggleBtn.textContent = "3DGS";
                splatToggleBtn.title = `Apple SHARP 3DGS (${Math.round(state.splatCount / 1000)}k splats, ${state.sharpDtype || "fp16"}, ${state.sharpTimeS.toFixed(2)}s, ${state.sharpVramGb.toFixed(1)} GB). Click for 2.5D Depth fallback.`;
            } else {
                splatToggleBtn.className = "ca-splat-toggle depth";
                splatToggleBtn.textContent = "2.5D";
                splatToggleBtn.title = "Using 2.5D Depth fallback. Click to switch back to 3DGS (SHARP).";
            }
        }
    }

    if (splatToggleBtn) {
        splatToggleBtn.addEventListener("click", (e) => {
            e.preventDefault();
            if (!state.splatReady) return;
            state.use3dgs = !state.use3dgs;
            refreshAll();
        });
    }

    if (anchorBtn) {
        anchorBtn.addEventListener("click", (e) => {
            e.preventDefault();
            state.pickingAnchor = !state.pickingAnchor;
            viewport.classList.toggle("picking", state.pickingAnchor);
            anchorBtn.classList.toggle("on", state.pickingAnchor);
            anchorBtn.textContent = state.pickingAnchor ? "Click Subject..." : (state.hasCustomAnchor ? "Anchor ✓" : "Anchor");
        });
    }

    if (ref3dToggleBtn) {
        ref3dToggleBtn.addEventListener("click", (e) => {
            e.preventDefault();
            state.use3dRef = !state.use3dRef;
            updateLiveChrome();
            if (state.waiting && state.canLivePreview && !isNeutralCamera(state.yaw, state.pitch, state.zoom)) {
                if (state.autoLive) scheduleLivePreview();
            }
        });
    }

    async function fetchAndLoadSplat(meta) {
        const seq = ++state.splatFetchSeq;
        state.splatStatus = "loading";
        state.splatMeta = meta;
        updateSplatChrome();
        try {
            const resp = await api.fetchApi(`/camera_adjust/splat/${encodeURIComponent(String(node.id))}?t=${Date.now()}`);
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const buf = await resp.arrayBuffer();
            if (seq !== state.splatFetchSeq || !state.waiting) return;
            const ok = splatRenderer.load(buf, meta);
            if (!ok) {
                state.splatStatus = "error";
                state.splatReady = false;
                state.sharpError = splatRenderer.supported ? "Empty/invalid splat buffer" : "WebGL 1.0 float/instancing unavailable";
            } else {
                state.splatStatus = "ready";
                state.splatReady = true;
                state.splatCount = Number(meta.splat_count || Math.floor(buf.byteLength / 32));
                state.sharpTimeS = Number(meta.sharp_time_s || 0);
                state.sharpVramGb = Number(meta.sharp_vram_gb || 0);
                state.sharpDtype = String(meta.sharp_dtype || "");
                state.sharpError = "";
            }
        } catch (err) {
            if (seq !== state.splatFetchSeq) return;
            state.splatStatus = "error";
            state.splatReady = false;
            state.sharpError = String(err && err.message ? err.message : err);
        }
        refreshAll();
    }

    function handleSplatReady(data) {
        if (!state.waiting) return;
        if (data && data.splat_ready) {
            fetchAndLoadSplat(data);
        }
    }

    function handleSplatStatus(data) {
        if (!data) return;
        state.splatStatus = data.splat_status || state.splatStatus;
        state.sharpError = data.sharp_error || "";
        if (state.splatStatus === "error") {
            state.splatReady = false;
            splatRenderer.disposeResources();
        }
        refreshAll();
    }

    // Which mesh to draw: the original draft at absolute angles, or the latest / pinned live
    // preview tilted by the RELATIVE camera change since that preview was rendered.
    function chooseOrbitSource() {
        const draft = { kind: "draft", color: colorTex, depth: depthTex, hasDepth: state.hasDepth, yaw: state.yaw, pitch: state.pitch, zoom: state.zoom, pivot: state.pivotDepth };
        if (!state.waiting || !state.hasImage) return draft;
        // Explicit "3D Draft" comparison view keeps the original draft mesh.
        const showingLiveImage = state.live && state.liveView === "live" && !state.liveInteracting && liveMatchesCurrent();
        if (state.pinned && state.pinnedMesh) {
            const pm = state.pinnedMesh;
            return {
                kind: "pinned",
                color: pinnedColorTex,
                depth: pinnedDepthTex,
                hasDepth: pm.hasDepth,
                yaw: wrap180(state.yaw - pm.yaw),
                pitch: Math.max(-60, Math.min(60, state.pitch - pm.pitch)),
                zoom: Math.max(-50, Math.min(50, state.zoom - pm.zoom)),
                pivot: pm.pivot,
            };
        }
        if (state.previewMesh && !showingLiveImage && !state.compareDraft) {
            const m = state.previewMesh;
            const dYaw = wrap180(state.yaw - m.yaw);
            const dPitch = state.pitch - m.pitch;
            if (Math.abs(dYaw) <= PREVIEW_ORBIT_MAX_DELTA_YAW && Math.abs(dPitch) <= PREVIEW_ORBIT_MAX_DELTA_PITCH) {
                return {
                    kind: "preview",
                    color: previewColorTex,
                    depth: previewDepthTex,
                    hasDepth: m.hasDepth,
                    yaw: dYaw,
                    pitch: Math.max(-60, Math.min(60, dPitch)),
                    zoom: Math.max(-50, Math.min(50, state.zoom - m.zoom)),
                    pivot: m.pivot,
                };
            }
        }
        return draft;
    }

    function renderFrame(targetWidth, targetHeight, fillViewport = false) {
        if (!gl || !program) return;
        const src = chooseOrbitSource();

        const w = Math.max(1, Math.floor(targetWidth));
        const h = Math.max(1, Math.floor(targetHeight));
        if (glCanvas.width !== w || glCanvas.height !== h) {
            glCanvas.width = w;
            glCanvas.height = h;
        }

        gl.viewport(0, 0, w, h);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.useProgram(program);

        const viewAspect = w / h;
        const imgAspect = state.imgW / Math.max(1, state.imgH);
        const planeH = 2.0;
        const planeW = planeH * imgAspect;

        const fovRad = (42.0 * Math.PI) / 180.0;
        const tanHalf = Math.tan(fovRad * 0.5);

        // Compute base camera distance so the entire image fits cleanly at yaw=0, pitch=0, zoom=0
        const distV = (planeH * 0.5) / tanHalf;
        const distH = (planeW * 0.5) / (tanHalf * viewAspect);
        const pad = fillViewport ? 1.0 : 1.04;
        const baseDist = Math.max(distV, distH) * pad;

        const zoomScale = src.zoom >= 0
            ? 1.0 + src.zoom / 50.0
            : 1.0 / (1.0 - src.zoom / 50.0);
        const dist = baseDist / zoomScale;

        // Prevent edge-on "paper sliver" at ±90° while keeping the clean side flip past 90°
        const absYaw = Math.abs(src.yaw);
        const yawSign = src.yaw < 0 ? -1 : (src.yaw > 0 ? 1 : 0);
        const visualYaw = absYaw <= 90
            ? yawSign * (absYaw / 90.0) * 62.0
            : yawSign * (118.0 + ((absYaw - 90.0) / 90.0) * 62.0);
        const yawRad = (visualYaw * Math.PI) / 180.0;
        const pitchRad = (src.pitch * Math.PI) / 180.0;

        const proj = mat4Perspective(fovRad, viewAspect, 0.05, 50.0);
        // Right-handed orbit: +yaw orbits camera to right (rotY(-yaw)), +pitch tilts up to high angle (rotX(+pitch))
        const panScaleMesh = dist * 0.55;
        const meshPanX = -((state.panX || 0) / 100.0) * panScaleMesh;
        const meshPanY = -((state.panY || 0) / 100.0) * panScaleMesh;
        const view = mat4Translate(meshPanX, meshPanY, -dist);
        const rot = mat4Multiply(mat4RotateX(pitchRad), mat4RotateY(-yawRad));
        const mvp = mat4Multiply(proj, mat4Multiply(view, rot));

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, src.color);
        gl.uniform1i(uniforms.u_colorTex, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, src.depth);
        gl.uniform1i(uniforms.u_depthTex, 1);

        gl.uniformMatrix4fv(uniforms.u_mvp, false, mvp);
        gl.uniform1f(uniforms.u_hasImage, state.hasImage ? 1.0 : 0.0);
        gl.uniform1f(uniforms.u_hasDepth, src.hasDepth ? 1.0 : 0.0);
        gl.uniform1f(uniforms.u_depthStrength, src.hasDepth ? state.depthStrength * 1.15 : 0.0);
        gl.uniform1f(uniforms.u_pivotDepth, src.pivot);
        gl.uniform1f(uniforms.u_planeW, planeW);
        gl.uniform1f(uniforms.u_planeH, planeH);
        gl.uniform2f(uniforms.u_anchor, state.anchorX, state.anchorY);
        gl.uniform2f(uniforms.u_texelSize, 1.0 / Math.max(1, state.imgW), 1.0 / Math.max(1, state.imgH));

        gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0);
    }

    function refreshAll() {
        yawInput.value = String(Math.round(state.yaw));
        pitchInput.value = String(Math.round(state.pitch));
        zoomInput.value = String(Math.round(state.zoom));
        if (panXInput) panXInput.value = String(Math.round(state.panX));
        if (panYInput) panYInput.value = String(Math.round(state.panY));
        depthInput.value = String(state.depthStrength.toFixed(2));

        yawVal.textContent = `${Math.round(state.yaw)}°`;
        pitchVal.textContent = `${Math.round(state.pitch)}°`;
        zoomVal.textContent = `${Math.round(state.zoom)}%`;
        if (panXVal) panXVal.textContent = `${Math.round(state.panX)}%`;
        if (panYVal) panYVal.textContent = `${Math.round(state.panY)}%`;
        depthVal.textContent = state.depthStrength.toFixed(2);

        // Status & mode badges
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

        if (state.hasDepth) {
            const srcLabel = state.depthSource === "external" ? "3D Depth (Ext)" : "3D Depth";
            depthBadge.textContent = srcLabel;
            depthBadge.className = "ca-badge depth3d";
            depthRow.classList.remove("muted");
            depthInput.disabled = false;
        } else {
            depthBadge.textContent = "2.5D";
            depthBadge.className = "ca-badge mode25d";
            depthRow.classList.add("muted");
            depthInput.disabled = true;
        }

        const canPlay = state.waiting && !state.submitting;
        const canRenderCached = !state.waiting && state.cached && state.hasImage && !state.submitting;
        playBtn.disabled = !(canPlay || canRenderCached);
        playBtn.textContent = canRenderCached ? "▶ Render Angle" : "▶ Play";
        skipBtn.disabled = !canPlay;
        playBtn.classList.toggle("active-pulse", canPlay);

        emptyMsg.style.display = state.hasImage ? "none" : "flex";
        if (!usingSplatNow()) {
            if (state.hasCustomAnchor) {
                const viewW = Math.max(120, viewport.clientWidth || 240);
                const viewH = Math.max(120, viewport.clientHeight || 200);
                const fit = computeFittedDraftRect(viewW, viewH, state.imgW || 1, state.imgH || 1);
                anchorDot.style.left = (fit.left + state.anchorX * fit.width) + "px";
                anchorDot.style.top = (fit.top + state.anchorY * fit.height) + "px";
                anchorDot.style.display = "block";
            } else {
                anchorDot.style.display = "none";
            }
        }

        const zone = getYawZoneInfo(state.yaw);
        zoneBadge.textContent = zone.label;
        zoneBadge.className = zone.isRear ? "ca-badge zone rear" : "ca-badge zone";

        const style = getPromptStyleFromNode(node, state.promptStyle);
        const scenePrompt = getScenePromptFromNode(node, state.scenePrompt);
        if (!state.promptManuallyEdited) {
            const moved = !isNeutralCamera(state.yaw, state.pitch, state.zoom, state.panX, state.panY);
            const use3dRefPrompt = moved && want3dRefForYaw(state.yaw);
            const promptText = use3dRefPrompt
                ? build3dRefPrompt(scenePrompt, state.sceneCard, style)
                : buildCameraPromptPreview(
                    state.yaw, state.pitch, state.zoom, state.anchorX, state.anchorY, style, scenePrompt,
                    state.sceneCard, state.draftOrientation, state.panX, state.panY
                );
            promptBox.value = promptText;
        }
        promptBox.classList.toggle("edited", state.promptManuallyEdited);

        const rect = viewport.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const vw = Math.max(120, rect.width * dpr);
        const vh = Math.max(120, rect.height * dpr);
        const use3dgs = usingSplatNow();
        splatCanvas.style.display = use3dgs ? "block" : "none";
        glCanvas.style.display = use3dgs ? "none" : "block";
        if (use3dgs) {
            layoutAndRenderSplat();
        } else {
            renderFrame(vw, vh, false);
        }
        drawOrbitGizmo(gizmoCanvas, state.yaw, state.pitch, state.zoom, state.hasDepth || use3dgs);
        updateSplatChrome();
        updateLiveChrome();
    }

    function captureCleanPreviewDataUrl() {
        const maxSide = 1024;
        const scale = maxSide / Math.max(state.imgW, state.imgH, 1);
        const cw = Math.max(64, Math.round(state.imgW * Math.min(1, scale)));
        const ch = Math.max(64, Math.round(state.imgH * Math.min(1, scale)));
        if (usingSplatNow()) {
            return splatRenderer.captureDataUrl(cw, ch, state.yaw, state.pitch, state.zoom, "image/png", 0.92, state.panX, state.panY);
        }
        if (!gl || !state.hasImage) return "";

        const prevW = glCanvas.width;
        const prevH = glCanvas.height;
        renderFrame(cw, ch, true);
        let dataUrl = "";
        try {
            dataUrl = glCanvas.toDataURL("image/png");
        } catch (err) {
            console.warn("[CameraAdjust] toDataURL failed:", err);
        }
        renderFrame(prevW, prevH, false);
        return dataUrl;
    }

    function uploadTexture(tex, img) {
        if (!gl) return;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    }

    function samplePivotDepth(img, ax, ay) {
        try {
            const c = document.createElement("canvas");
            c.width = img.naturalWidth || img.width;
            c.height = img.naturalHeight || img.height;
            const ctx = c.getContext("2d");
            if (!ctx || c.width === 0 || c.height === 0) return 0.5;
            ctx.drawImage(img, 0, 0);
            const sx = Math.max(0, Math.min(c.width - 1, Math.round(ax * (c.width - 1))));
            const sy = Math.max(0, Math.min(c.height - 1, Math.round(ay * (c.height - 1))));
            const d = ctx.getImageData(sx, sy, 1, 1).data;
            return d[0] / 255.0;
        } catch {
            return 0.5;
        }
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

    // -----------------------------------------------------------------------
    // Option 3: lazy on-release live preview
    // -----------------------------------------------------------------------
    let liveDebounceTimer = null;
    let livePollTimer = null;
    let previewMeshSeq = 0;

    function currentCamera() {
        return { yaw: state.yaw, pitch: state.pitch, zoom: state.zoom, panX: state.panX, panY: state.panY };
    }

    function cancelLiveDebounce() {
        if (liveDebounceTimer !== null) {
            clearTimeout(liveDebounceTimer);
            liveDebounceTimer = null;
        }
    }

    function stopLivePolling() {
        if (livePollTimer !== null) {
            clearInterval(livePollTimer);
            livePollTimer = null;
        }
    }

    function liveMatchesCurrent() {
        if (!state.live || !sameCamera(state.live, currentCamera()) || state.live.prompt !== promptBox.value) {
            return false;
        }
        if (state.live.want3dRef !== undefined) {
            const want = want3dRefForYaw(state.yaw);
            if (Boolean(state.live.want3dRef) !== want) return false;
            if (want && state.live.reqDenoise !== undefined) {
                return Math.abs(Number(state.live.reqDenoise) - Number(state.preview3dDenoise)) < 0.009;
            }
        }
        return true;
    }

    function updateLiveChrome() {
        updateDraftSelect();
        const avail = state.canLivePreview && state.waiting;
        liveControls.classList.toggle("visible", avail);
        if (pinBaseBtn) {
            const canPin = Boolean(state.live) || state.pinned;
            pinBaseBtn.disabled = state.submitting || !canPin;
            pinBaseBtn.classList.toggle("pinned", state.pinned);
            pinBaseBtn.textContent = state.pinned ? "Pinned ✓" : "Pin as Base";
            pinBaseBtn.title = state.pinned
                ? "This live preview is pinned as image2 for further previews. Click to unpin."
                : "Pin the current live preview as the base: further previews use the draft (image1) + this view (image2)";
        }
        if (!avail) {
            liveImg.style.display = "none";
            livePill.style.display = "none";
            return;
        }
        renderPreviewBtn.disabled = state.submitting || !state.hasImage;
        if (ref3dToggleBtn) {
            const showRefBtn = Boolean(usingSplatNow());
            ref3dToggleBtn.style.display = showRefBtn ? "" : "none";
            if (showRefBtn) {
                const rearAutoSkip = Math.abs(state.yaw) > REF3D_MAX_YAW_DEG;
                if (rearAutoSkip) {
                    ref3dToggleBtn.classList.remove("on");
                    ref3dToggleBtn.textContent = "3D Ref: Off (>85°)";
                    ref3dToggleBtn.title = "Auto-skipped past ±85° yaw so black disoccluded splat backs do not pull the camera back. Preference: " + (state.use3dRef ? "On" : "Off") + ".";
                } else {
                    ref3dToggleBtn.classList.toggle("on", state.use3dRef);
                    ref3dToggleBtn.textContent = state.use3dRef ? "3D Ref: On" : "3D Ref: Off";
                    ref3dToggleBtn.title = state.use3dRef
                        ? "Using hole-filled 3DGS render as image1 + VAE init-latent (draft becomes image2 identity ref). Auto-skips past ±85° yaw."
                        : "3DGS reference disabled — Live Preview uses text + draft (image1) only.";
                }
            }
        }
        if (denoiseRow && denoiseInput && denoiseVal) {
            const active3d = Boolean(usingSplatNow() && want3dRefForYaw(state.yaw) && !state.pinned);
            denoiseRow.classList.toggle("muted", !active3d);
            denoiseInput.disabled = !active3d || state.submitting;
            denoiseInput.value = Number(state.preview3dDenoise).toFixed(2);
            denoiseVal.textContent = Number(state.preview3dDenoise).toFixed(2);
        }
        autoToggleBtn.classList.toggle("on", state.autoLive);
        autoToggleBtn.textContent = state.autoLive ? "Auto: On" : "Auto: Off";
        autoToggleBtn.title = state.autoLive
            ? "Auto on release is on. Click to render only with the Render Preview button."
            : "Manual mode: use Render Preview. Click to enable auto render on release.";

        const hasLive = liveMatchesCurrent();
        viewToggleBtn.style.display = hasLive ? "" : "none";
        const showingLive = hasLive && state.liveView === "live" && !state.liveInteracting;
        viewToggleBtn.textContent = showingLive ? "Showing: Live Preview" : "Showing: 3D Draft";
        viewToggleBtn.title = showingLive ? "Click to compare with the 3D draft mesh" : "Click to show the rendered live preview";

        liveImg.style.display = showingLive ? "block" : "none";
        if (showingLive && liveImg.getAttribute("src") !== state.live.src) {
            liveImg.setAttribute("src", state.live.src);
        }

        livePill.className = "ca-live-pill";
        if (state.liveRendering) {
            livePill.classList.add("rendering");
            livePill.innerHTML = '<span class="ca-spinner"></span><span>Rendering preview...</span>';
            livePill.style.display = "inline-flex";
        } else if (state.liveError) {
            livePill.classList.add("error");
            livePill.textContent = state.liveError;
            livePill.style.display = "inline-flex";
        } else if (showingLive) {
            livePill.classList.add("ready");
            const w = state.live.width || state.previewSize;
            const t = state.live.cached ? "Cached" : (Number(state.live.elapsed || 0).toFixed(1) + "s");
            const dVal = state.live.denoise !== undefined ? Number(state.live.denoise) : 1.0;
            const refTag = state.live.used3dRef
                ? (" · 3D Ref" + (dVal < 0.999 ? (" d=" + dVal.toFixed(2)) : ""))
                : "";
            livePill.textContent = "Live Preview" + refTag + " · " + w + "px · " + t;
            livePill.style.display = "inline-flex";
        } else {
            livePill.style.display = "none";
        }
    }

    function effectiveDraftOrientation() {
        if (state.draftOrientation !== null && state.draftOrientation !== undefined) return state.draftOrientation;
        if (state.sceneCard && state.sceneCard.draft_orientation) return state.sceneCard.draft_orientation;
        return "relative";
    }

    function updateDraftSelect() {
        if (!draftSelect) return;
        draftSelect.style.display = state.waiting ? "" : "none";
        const eff = effectiveDraftOrientation();
        if (draftSelect.value !== eff) draftSelect.value = eff;
        const pending = state.vlmStatus === "pending" && state.draftOrientation === null;
        draftSelect.classList.toggle("pending", pending);
        if (pending && eff === "relative") {
            draftSelect.options[0].textContent = "Draft: analyzing…";
        } else {
            draftSelect.options[0].textContent = "Draft: Relative (No VLM)";
        }
    }

    function resetLivePreview() {
        cancelLiveDebounce();
        stopLivePolling();
        state.live = null;
        state.previewMesh = null;
        state.pinned = false;
        state.pinnedMesh = null;
        state.compareDraft = false;
        state.liveView = "draft";
        state.liveRendering = false;
        state.liveError = "";
        state.liveActiveReq = null;
        state.liveInteracting = false;
        liveImg.removeAttribute("src");
    }

    // Called as soon as the user starts dragging / moving a slider: back to the 60 FPS mesh.
    function beginLiveInteraction() {
        if (!state.canLivePreview) return;
        cancelLiveDebounce();
        state.liveInteracting = true;
        state.compareDraft = false;
        state.liveActiveReq = null; // any in-flight response becomes stale
        state.liveRendering = false;
        stopLivePolling();
        if (state.liveView === "live") state.liveView = "draft";
        updateLiveChrome();
    }

    function endLiveInteraction(scheduleAuto) {
        if (!state.canLivePreview) return;
        state.liveInteracting = false;
        if (scheduleAuto && state.autoLive) scheduleLivePreview();
        updateLiveChrome();
    }

    function scheduleLivePreview() {
        if (!state.canLivePreview || !state.waiting || !state.autoLive) return;
        cancelLiveDebounce();
        liveDebounceTimer = setTimeout(() => {
            liveDebounceTimer = null;
            if (state.liveInteracting) return;
            requestLivePreview();
        }, LIVE_DEBOUNCE_MS);
    }

    function startLivePolling(reqId) {
        stopLivePolling();
        livePollTimer = setInterval(async () => {
            if (!state.waiting || !state.liveActiveReq || state.liveActiveReq.id !== reqId) {
                stopLivePolling();
                return;
            }
            try {
                const resp = await api.fetchApi("/camera_adjust/preview?node_id=" + encodeURIComponent(String(node.id)));
                if (!resp.ok) return;
                const data = await resp.json();
                if (data && data.preview && String(data.preview.request_id) === String(reqId)) {
                    handlePreviewReady(data.preview);
                }
            } catch {
                // transient
            }
        }, LIVE_POLL_MS);
    }

    async function requestLivePreview() {
        if (!state.canLivePreview || !state.waiting || !state.hasImage || state.submitting) return;
        cancelLiveDebounce();
        const cam = currentCamera();
        const prompt = promptBox.value || "";
        const neutral = isNeutralCamera(cam.yaw, cam.pitch, cam.zoom, cam.panX, cam.panY) && !state.promptManuallyEdited;
        if (neutral) {
            state.liveActiveReq = null;
            state.liveRendering = false;
            state.liveView = "draft";
            stopLivePolling();
            updateLiveChrome();
            return;
        }
        const want3dRef = want3dRefForYaw(cam.yaw);
        const reqDenoise = Number(state.preview3dDenoise) || DEFAULT_PREVIEW_3D_DENOISE;
        if (
            state.live
            && sameCamera(state.live, cam)
            && state.live.prompt === prompt
            && Boolean(state.live.want3dRef) === want3dRef
            && (!want3dRef || Math.abs(Number(state.live.reqDenoise ?? DEFAULT_PREVIEW_3D_DENOISE) - reqDenoise) < 0.009)
        ) {
            state.liveView = "live";
            state.liveRendering = false;
            updateLiveChrome();
            return;
        }
        let renderRefB64 = "";
        if (want3dRef) {
            const refMax = 512;
            const refW0 = splatRenderer.srcW || state.imgW || 512;
            const refH0 = splatRenderer.srcH || state.imgH || 512;
            const refScale = Math.min(1, refMax / Math.max(refW0, refH0, 1));
            const rw = Math.max(64, Math.round(refW0 * refScale));
            const rh = Math.max(64, Math.round(refH0 * refScale));
            renderRefB64 = splatRenderer.captureDataUrl(rw, rh, cam.yaw, cam.pitch, cam.zoom, "image/png", 0.92, cam.panX, cam.panY);
        }
        const reqId = String(Date.now()) + "-" + String(++state.liveReqSeq);
        state.liveActiveReq = {
            id: reqId, yaw: cam.yaw, pitch: cam.pitch, zoom: cam.zoom,
            panX: cam.panX, panY: cam.panY, prompt: prompt,
            want3dRef: Boolean(want3dRef && renderRefB64),
            reqDenoise: reqDenoise,
        };
        state.liveRendering = true;
        state.liveError = "";
        updateLiveChrome();
        try {
            const payload = {
                node_id: String(node.id),
                request_id: reqId,
                yaw: cam.yaw,
                pitch: cam.pitch,
                zoom: cam.zoom,
                pan_x: cam.panX,
                pan_y: cam.panY,
                prompt: prompt,
                custom_edited: Boolean(state.promptManuallyEdited),
                draft_orientation: effectiveDraftOrientation(),
                preview_3d_denoise: reqDenoise,
            };
            if (renderRefB64) payload.render_ref_b64 = renderRefB64;
            const resp = await api.fetchApi("/camera_adjust/render_preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await resp.json().catch(() => ({}));
            if (!state.liveActiveReq || state.liveActiveReq.id !== reqId) return;
            if (!resp.ok || data.status === "disabled" || data.status === "resumed" || data.status === "error") {
                state.liveRendering = false;
                state.liveActiveReq = null;
                if (data.status === "disabled") state.canLivePreview = false;
                else if (data.status !== "resumed") state.liveError = "Preview unavailable";
                updateLiveChrome();
                return;
            }
            if (data.status === "cached" || data.status === "original") {
                handlePreviewReady(data);
                return;
            }
            startLivePolling(reqId);
        } catch (err) {
            console.warn("[CameraAdjust] render_preview request failed:", err);
            if (state.liveActiveReq && state.liveActiveReq.id === reqId) {
                state.liveRendering = false;
                state.liveActiveReq = null;
                state.liveError = "Preview request failed";
                updateLiveChrome();
            }
        }
    }

    function handlePreviewStatus(data) {
        if (!data || !state.liveActiveReq) return;
        if (String(data.request_id) !== String(state.liveActiveReq.id)) return;
        if (data.status === "rendering") {
            state.liveRendering = true;
            updateLiveChrome();
        }
    }

    function handlePreviewReady(data) {
        if (!data || !state.waiting) return;
        const active = state.liveActiveReq;
        // Ignore stale responses: superseded request, user dragging again, or camera/prompt changed.
        if (!active || String(data.request_id) !== String(active.id)) return;
        if (state.liveInteracting) return;
        if (!sameCamera(active, currentCamera()) || active.prompt !== (promptBox.value || "")) return;

        stopLivePolling();
        state.liveActiveReq = null;
        state.liveRendering = false;

        if (data.kind === "error") {
            state.liveError = "Preview failed";
            console.warn("[CameraAdjust] Live preview failed:", data.message);
            updateLiveChrome();
            return;
        }
        if (data.kind === "original" || !data.image_b64) {
            state.liveView = "draft";
            updateLiveChrome();
            return;
        }
        state.live = {
            src: data.image_b64,
            yaw: active.yaw,
            pitch: active.pitch,
            zoom: active.zoom,
            panX: active.panX || 0,
            panY: active.panY || 0,
            prompt: active.prompt,
            elapsed: Number(data.elapsed) || 0,
            cached: Boolean(data.cached),
            width: Number(data.width) || state.previewSize,
            height: Number(data.height) || 0,
            depthSrc: typeof data.depth_b64 === "string" ? data.depth_b64 : "",
            used3dRef: Boolean(data.used_3d_ref),
            want3dRef: Boolean(active.want3dRef),
            reqDenoise: Number(active.reqDenoise ?? DEFAULT_PREVIEW_3D_DENOISE),
            denoise: data.denoise !== undefined ? Number(data.denoise) : 1.0,
        };
        state.liveError = "";
        state.liveView = "live";
        state.compareDraft = false;
        updateLiveChrome();
        preparePreviewMesh(state.live);
    }

    // Upload the live preview (+ its depth) so the next drag orbits THIS view instead of the draft.
    async function preparePreviewMesh(live) {
        const seq = ++previewMeshSeq;
        try {
            const img = await loadImageFromUri(live.src);
            let dImg = null;
            if (live.depthSrc) {
                try {
                    dImg = await loadImageFromUri(live.depthSrc);
                } catch {
                    dImg = null;
                }
            }
            if (seq !== previewMeshSeq || state.live !== live || !state.waiting) return;
            uploadTexture(previewColorTex, img);
            if (dImg) uploadTexture(previewDepthTex, dImg);
            state.previewMesh = {
                yaw: live.yaw,
                pitch: live.pitch,
                zoom: live.zoom,
                hasDepth: Boolean(dImg),
                pivot: dImg ? samplePivotDepth(dImg, state.anchorX, state.anchorY) : 0.5,
                src: live.src,
                depthSrc: live.depthSrc || "",
            };
            if (state.liveInteracting) refreshAll();
        } catch (err) {
            console.warn("[CameraAdjust] Failed to prepare preview mesh:", err);
        }
    }

    async function setPinned(pin) {
        if (!state.waiting) return;
        if (pin && !state.previewMesh && !state.live) return;
        try {
            const resp = await api.fetchApi("/camera_adjust/pin_preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ node_id: String(node.id), pin: Boolean(pin) }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!pin) {
                state.pinned = false;
                state.pinnedMesh = null;
                updateLiveChrome();
                refreshAll();
                return;
            }
            if (!resp.ok || !data.pinned) {
                console.warn("[CameraAdjust] pin_preview failed:", data);
                return;
            }
            let m = state.previewMesh;
            if (!m && state.live) {
                // Depth/texture upload still in flight: build the pinned snapshot from the live preview.
                let hasDepth = false;
                let pivot = 0.5;
                try {
                    const img = await loadImageFromUri(state.live.src);
                    uploadTexture(previewColorTex, img);
                    if (state.live.depthSrc) {
                        const dImg = await loadImageFromUri(state.live.depthSrc);
                        uploadTexture(previewDepthTex, dImg);
                        hasDepth = true;
                        pivot = samplePivotDepth(dImg, state.anchorX, state.anchorY);
                    }
                } catch (err) {
                    console.warn("[CameraAdjust] Failed to load live preview for pinning:", err);
                }
                m = {
                    yaw: state.live.yaw, pitch: state.live.pitch, zoom: state.live.zoom,
                    hasDepth: hasDepth, pivot: pivot, src: state.live.src, depthSrc: state.live.depthSrc || "",
                };
                state.previewMesh = m;
            }
            if (m) {
                // Copy the preview textures into the pinned texture slots.
                try {
                    const img = await loadImageFromUri(m.src);
                    uploadTexture(pinnedColorTex, img);
                    if (m.depthSrc) {
                        const dImg = await loadImageFromUri(m.depthSrc);
                        uploadTexture(pinnedDepthTex, dImg);
                    }
                } catch (err) {
                    console.warn("[CameraAdjust] Failed to copy pinned preview:", err);
                }
                state.pinnedMesh = Object.assign({}, m);
                state.pinned = true;
            }
            updateLiveChrome();
            refreshAll();
        } catch (err) {
            console.warn("[CameraAdjust] pin_preview request failed:", err);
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
        state.depthSource = data.depth_source || (data.has_depth ? "auto" : "off");
        state.yaw = typeof data.horizontal === "number" ? data.horizontal : 0;
        state.pitch = typeof data.vertical === "number" ? data.vertical : 0;
        state.zoom = typeof data.zoom === "number" ? data.zoom : 0;

        resetLivePreview();
        state.sceneCard = data.scene_card && typeof data.scene_card === "object" ? data.scene_card : null;
        state.vlmStatus = typeof data.vlm_status === "string" ? data.vlm_status : "off";
        state.draftOrientation = null;
        state.canLivePreview = Boolean(data.can_live_preview);
        state.liveMode = typeof data.live_preview_mode === "string" ? data.live_preview_mode : "Auto on Release";
        state.autoLive = state.liveMode === "Auto on Release";
        state.previewSize = Number(data.preview_size) || 384;
        state.previewSteps = Number(data.preview_steps) || 3;
        state.preview3dMode = typeof data.preview_3d_mode === "string" ? data.preview_3d_mode : "3DGS (SHARP)";
        state.use3dgs = state.preview3dMode === "3DGS (SHARP)";
        state.splatStatus = typeof data.splat_status === "string" ? data.splat_status : "off";
        state.splatReady = false;
        state.splatCount = 0;
        state.sharpError = typeof data.sharp_error === "string" ? data.sharp_error : "";
        state.panX = 0;
        state.panY = 0;
        state.hasCustomAnchor = false;
        state.pickingAnchor = false;
        viewport.classList.remove("picking");
        if (anchorBtn) { anchorBtn.classList.remove("on"); anchorBtn.textContent = "Anchor"; }
        state.splatFetchSeq++;
        splatRenderer.disposeResources();

        if (data.preview_image) {
            try {
                const img = await loadImageFromUri(data.preview_image);
                state.imgW = data.width || img.naturalWidth || 512;
                state.imgH = data.height || img.naturalHeight || 512;
                uploadTexture(colorTex, img);
                state.hasImage = true;
            } catch (err) {
                console.warn("[CameraAdjust] Failed to load preview image:", err);
                state.hasImage = false;
            }
        }

        if (data.has_depth && data.depth_image) {
            try {
                const dImg = await loadImageFromUri(data.depth_image);
                uploadTexture(depthTex, dImg);
                state.lastDepthImg = dImg;
                state.pivotDepth = samplePivotDepth(dImg, state.anchorX, state.anchorY);
                state.hasDepth = true;
            } catch (err) {
                console.warn("[CameraAdjust] Failed to load depth image:", err);
                state.hasDepth = false;
            }
        } else {
            state.hasDepth = false;
            state.pivotDepth = 0.5;
        }

        if (data.splat_ready) {
            fetchAndLoadSplat(data);
        }
        refreshAll();
    }

    function clearWaitingState() {
        state.waiting = false;
        state.submitting = false;
        cancelLiveDebounce();
        stopLivePolling();
        state.liveRendering = false;
        state.liveActiveReq = null;
        // Keep the loaded 3DGS/2.5D scene live in Cached mode so the user can queue more angles without re-running Pass 1!
        if (state.hasImage) {
            state.cached = true;
        } else {
            state.cached = false;
            state.splatFetchSeq++;
            state.splatReady = false;
            if (state.splatStatus === "loading" || state.splatStatus === "pending") state.splatStatus = "off";
            splatRenderer.disposeResources();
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
        let previewB64 = null;
        let renderRefB64 = null;
        let depthCaptureB64 = null;
        const pass2Use3dRef = Boolean(!skipped && isShifted && usingSplatNow() && want3dRefForYaw(state.yaw) && !state.pinned);
        if (!skipped && isShifted) {
            // If the rendered live preview is currently shown, send it; otherwise capture the WebGL mesh.
            const liveShown = state.canLivePreview && state.liveView === "live" && liveMatchesCurrent()
                && liveImg.style.display !== "none";
            previewB64 = liveShown ? state.live.src : captureCleanPreviewDataUrl();
            if (usingSplatNow()) {
                // Always export rotated 3DGS inverse depth (regardless of 3D Ref toggle) for Depth Control LoRA.
                depthCaptureB64 = splatRenderer.captureDepthDataUrl(1024, state.yaw, state.pitch, state.zoom, state.panX, state.panY);
            }
            if (pass2Use3dRef) {
                const refMax = 1024;
                const refW0 = splatRenderer.srcW || state.imgW || 1024;
                const refH0 = splatRenderer.srcH || state.imgH || 1024;
                const refScale = Math.min(1, refMax / Math.max(refW0, refH0, 1));
                const rw = Math.max(64, Math.round(refW0 * refScale));
                const rh = Math.max(64, Math.round(refH0 * refScale));
                renderRefB64 = splatRenderer.captureDataUrl(rw, rh, state.yaw, state.pitch, state.zoom, "image/png", 0.92, state.panX, state.panY);
            }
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
            preview_b64: previewB64,
            custom_prompt: promptBox.value,
            custom_prompt_edited: Boolean(state.promptManuallyEdited),
            draft_orientation: effectiveDraftOrientation(),
            use_3d_ref: Boolean(pass2Use3dRef && renderRefB64),
            render_ref_b64: renderRefB64 || null,
            ref_capture_b64: renderRefB64 || null,
            depth_capture_b64: depthCaptureB64 || null,
            preview_3d_denoise: Number(state.preview3dDenoise) || DEFAULT_PREVIEW_3D_DENOISE,
        };
    }

    async function submitDecision(skipped) {
        if (!state.waiting || state.submitting) return;
        state.submitting = true;
        refreshAll();
        cancelLiveDebounce();
        stopLivePolling();

        const bodyObj = buildCurrentAnglePayload(skipped);
        // Keep the loaded 3DGS/2.5D scene live in Cached mode so the user can render more angles
        // without re-running Pass 1 (splat resources are freed when a new Pass 1 loads or node is removed).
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
        cancelLiveDebounce();
        stopLivePolling();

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
    // UI Events
    // -----------------------------------------------------------------------
    promptBox.addEventListener("input", () => {
        state.promptManuallyEdited = true;
        promptBox.classList.add("edited");
        // Manual prompt edits are reflected in the live preview (sent with the request).
        if (state.canLivePreview && state.waiting) {
            if (state.liveView === "live") state.liveView = "draft";
            state.liveActiveReq = null;
            state.liveRendering = false;
            stopLivePolling();
            updateLiveChrome();
            if (state.autoLive) scheduleLivePreview();
        }
    });

    yawInput.addEventListener("input", () => {
        beginLiveInteraction();
        state.yaw = parseFloat(yawInput.value) || 0;
        state.promptManuallyEdited = false;
        refreshAll();
    });
    yawInput.addEventListener("change", () => {
        endLiveInteraction(true);
    });
    yawInput.addEventListener("pointerdown", () => beginLiveInteraction());
    yawInput.addEventListener("pointerup", () => endLiveInteraction(true));
    yawInput.addEventListener("keyup", () => endLiveInteraction(true));
    pitchInput.addEventListener("input", () => {
        beginLiveInteraction();
        state.pitch = parseFloat(pitchInput.value) || 0;
        state.promptManuallyEdited = false;
        refreshAll();
    });
    pitchInput.addEventListener("change", () => {
        endLiveInteraction(true);
    });
    pitchInput.addEventListener("pointerdown", () => beginLiveInteraction());
    pitchInput.addEventListener("pointerup", () => endLiveInteraction(true));
    pitchInput.addEventListener("keyup", () => endLiveInteraction(true));
    zoomInput.addEventListener("input", () => {
        beginLiveInteraction();
        state.zoom = parseFloat(zoomInput.value) || 0;
        state.promptManuallyEdited = false;
        refreshAll();
    });
    zoomInput.addEventListener("change", () => {
        endLiveInteraction(true);
    });
    zoomInput.addEventListener("pointerdown", () => beginLiveInteraction());
    zoomInput.addEventListener("pointerup", () => endLiveInteraction(true));
    zoomInput.addEventListener("keyup", () => endLiveInteraction(true));
    depthInput.addEventListener("input", () => {
        state.depthStrength = parseFloat(depthInput.value) || 0;
        refreshAll();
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
        state.preview3dDenoise = DEFAULT_PREVIEW_3D_DENOISE;
        state.anchorX = 0.5;
        state.anchorY = 0.5;
        state.hasCustomAnchor = false;
        state.pickingAnchor = false;
        if (splatRenderer) splatRenderer.customPivot = null;
        viewport.classList.remove("picking");
        if (anchorBtn) {
            anchorBtn.classList.remove("on");
            anchorBtn.textContent = "Anchor";
        }
        state.promptManuallyEdited = false;
        const wasPinned = state.pinned;
        resetLivePreview();
        state.live = null;
        if (wasPinned && state.waiting) setPinned(false);
        refreshAll();
    }

    resetBtn.addEventListener("click", () => {
        resetCameraToDraft();
    });

    renderPreviewBtn.addEventListener("click", () => {
        state.liveInteracting = false;
        requestLivePreview();
    });
    autoToggleBtn.addEventListener("click", () => {
        state.autoLive = !state.autoLive;
        if (!state.autoLive) cancelLiveDebounce();
        updateLiveChrome();
    });
    viewToggleBtn.addEventListener("click", () => {
        if (!liveMatchesCurrent()) return;
        state.liveView = state.liveView === "live" ? "draft" : "live";
        state.compareDraft = state.liveView !== "live";
        updateLiveChrome();
        refreshAll();
    });

    if (pinBaseBtn) {
        pinBaseBtn.addEventListener("click", () => {
            if (state.pinned) setPinned(false);
            else setPinned(true);
        });
    }

    if (draftSelect) {
        draftSelect.addEventListener("change", () => {
            state.draftOrientation = normalizeOrientation(draftSelect.value) || "relative";
            state.promptManuallyEdited = false;
            refreshAll();
            if (state.canLivePreview && state.waiting) {
                state.liveActiveReq = null;
                state.liveRendering = false;
                stopLivePolling();
                if (state.liveView === "live") state.liveView = "draft";
                if (state.autoLive) scheduleLivePreview();
                else updateLiveChrome();
            }
        });
    }

    // Mouse drag to orbit Yaw/Pitch
    let dragging = false;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragStartYaw = 0;
    let dragStartPitch = 0;

    if (panXInput) {
        panXInput.addEventListener("pointerdown", () => beginLiveInteraction());
        panXInput.addEventListener("input", () => {
            state.panX = Number(panXInput.value) || 0;
            state.promptManuallyEdited = false;
            refreshAll();
        });
        panXInput.addEventListener("change", () => endLiveInteraction(true));
    }
    if (panYInput) {
        panYInput.addEventListener("pointerdown", () => beginLiveInteraction());
        panYInput.addEventListener("input", () => {
            state.panY = Number(panYInput.value) || 0;
            state.promptManuallyEdited = false;
            refreshAll();
        });
        panYInput.addEventListener("change", () => endLiveInteraction(true));
    }
    if (denoiseInput) {
        denoiseInput.addEventListener("pointerdown", () => beginLiveInteraction());
        denoiseInput.addEventListener("input", () => {
            const v = Math.max(0.45, Math.min(1.0, Number(denoiseInput.value) || DEFAULT_PREVIEW_3D_DENOISE));
            state.preview3dDenoise = Math.round(v * 100) / 100;
            if (denoiseVal) denoiseVal.textContent = state.preview3dDenoise.toFixed(2);
            updateLiveChrome();
        });
        denoiseInput.addEventListener("change", () => endLiveInteraction(true));
    }

    function pickAnchorAtClientPos(clientX, clientY) {
        const targetEl = usingSplatNow() ? splatCanvas : viewport;
        const r = targetEl.getBoundingClientRect();
        if (r.width <= 1 || r.height <= 1) return false;
        const normU = Math.max(0.0, Math.min(1.0, (clientX - r.left) / r.width));
        const normV = Math.max(0.0, Math.min(1.0, (clientY - r.top) / r.height));
        if (usingSplatNow()) {
            const pt = splatRenderer.pick3DPoint(normU, normV, state.yaw, state.pitch, state.zoom, state.panX, state.panY);
            if (!pt) return false;
            splatRenderer.customPivot = pt;
            // Zero-jump invariant orbit keeps current yaw/pitch/zoom/pan visually identical!
            state.anchorX = normU;
            state.anchorY = normV;
            state.hasCustomAnchor = true;
        } else {
            state.anchorX = normU;
            state.anchorY = normV;
            state.hasCustomAnchor = true;
            if (state.hasDepth && state.lastDepthImg) {
                state.pivotDepth = samplePivotDepth(state.lastDepthImg, normU, normV);
            }
        }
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
            beginLiveInteraction();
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
        beginLiveInteraction();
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
        if (e.type === "pointercancel") endLiveInteraction(false);
        else endLiveInteraction(true);
    };
    viewport.addEventListener("pointerup", endDrag);
    viewport.addEventListener("pointercancel", endDrag);

    // Scroll wheel to Zoom
    viewport.addEventListener("wheel", (e) => {
        e.preventDefault();
        const delta = e.deltaY < 0 ? 4 : -4;
        beginLiveInteraction();
        state.zoom = Math.max(-50, Math.min(50, state.zoom + delta));
        state.promptManuallyEdited = false;
        refreshAll();
        // Wheel has no "release" event: treat 450 ms of no scrolling as the release.
        endLiveInteraction(true);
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
    const BASE_PROMPT_H = 58;
    const BASE_WIDGET_H = 495;
    let lastExtraPromptH = 0;
    const widget = node.addDOMWidget("camera_adjust_ui", "custom", root, {
        serialize: false,
        hideOnZoom: false,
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
            const nextH = Math.max(660 + extra, (node.size[1] || 660) + delta);
            node.setSize?.([node.size[0], nextH]);
            node.setDirtyCanvas?.(true, true);
        }
    });
    promptResizeObserver.observe(promptBox);

    // Enforce comfortable minimum node size
    const origMin = [430, 660];
    if (!node.size || node.size[0] < origMin[0] || node.size[1] < origMin[1]) {
        node.setSize?.([Math.max(node.size?.[0] || 0, origMin[0]), Math.max(node.size?.[1] || 0, origMin[1])]);
    }

    const controller = {
        node,
        applyWaitingPayload,
        clearWaitingState,
        refreshAll,
        handlePreviewReady,
        handlePreviewStatus,
        applySceneCard,
        handleSplatReady,
        handleSplatStatus,
        dispose() {
            cancelLiveDebounce();
            stopLivePolling();
            state.splatFetchSeq++;
            splatRenderer.dispose();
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

        api.addEventListener("camera_adjust.preview_ready", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl && ctrl.handlePreviewReady) {
                ctrl.handlePreviewReady(data);
            }
        });

        api.addEventListener("camera_adjust.preview_status", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl && ctrl.handlePreviewStatus) {
                ctrl.handlePreviewStatus(data);
            }
        });

        api.addEventListener("camera_adjust.splat_ready", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl && ctrl.handleSplatReady) {
                ctrl.handleSplatReady(data);
            }
        });

        api.addEventListener("camera_adjust.splat_status", (event) => {
            const data = event.detail;
            if (!data || data.node_id === undefined) return;
            const ctrl = findControllerByNodeId(data.node_id);
            if (ctrl && ctrl.handleSplatStatus) {
                ctrl.handleSplatStatus(data);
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
