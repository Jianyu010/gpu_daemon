#!/usr/bin/env python3
"""Generate a layered, compact Excalidraw diagram of the TAPID module map."""
import json, random, time

random.seed(7)
def nonce(): return random.randint(1, 2**31)
def ms(): return int(time.time() * 1000)

PALETTE = {
    "api":  ("#1971c2", "#a5d8ff"),
    "host": ("#2f9e44", "#b2f2bb"),
    "dev":  ("#e03131", "#ffc9c9"),
    "conn": ("#495057", "#ced4da"),
    "zone": ("#868e96", "transparent"),
}

elements = []

def rect(key, x, y, w, h, kind, dashed=False, rounded=True):
    s, b = PALETTE[kind]
    e = {
        "id": key, "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": s, "backgroundColor": b,
        "fillStyle": "solid", "strokeWidth": 2,
        "strokeStyle": "dashed" if dashed else "solid",
        "roughness": 1, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": {"type": 3} if rounded else None,
        "seed": nonce(), "versionNonce": nonce(), "version": 1,
        "isDeleted": False, "boundElements": [], "updated": ms(),
        "link": None, "locked": False,
    }
    elements.append(e)
    return e

def diamond(key, x, y, w, h, kind):
    s, b = PALETTE[kind]
    elements.append({
        "id": key, "type": "diamond", "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": s, "backgroundColor": b,
        "fillStyle": "solid", "strokeWidth": 2, "strokeStyle": "dashed",
        "roughness": 1, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": None, "seed": nonce(), "versionNonce": nonce(),
        "version": 1, "isDeleted": False, "boundElements": [], "updated": ms(),
        "link": None, "locked": False,
    })

def text(x, y, w, h, s, size=14, color="#1e1e1e", align="center"):
    elements.append({
        "id": f"t{nonce()}", "type": "text", "x": x, "y": y,
        "width": w, "height": h, "angle": 0, "strokeColor": color,
        "backgroundColor": "transparent", "fillStyle": "solid",
        "strokeWidth": 1, "strokeStyle": "solid", "roughness": 1,
        "opacity": 100, "groupIds": [], "frameId": None, "roundness": None,
        "seed": nonce(), "versionNonce": nonce(), "version": 1,
        "isDeleted": False, "boundElements": [], "updated": ms(),
        "link": None, "locked": False, "fontSize": size, "fontFamily": 2,
        "text": s, "textAlign": align, "verticalAlign": "top",
        "containerId": None, "originalText": s, "lineHeight": 1.25,
        "baseline": int(size),
    })

def box(key, x, y, w, h, label, kind):
    """rect + centered multiline text"""
    rect(key, x, y, w, h, kind)
    lines = label.split("\n")
    size = 13
    th = len(lines) * size * 1.25
    text(x + 6, y + (h - th) / 2, w - 12, th, label, size=size)

def conn(key, x, y, w, h, label):
    diamond(key, x, y, w, h, "conn")
    lines = label.split("\n")
    size = 11
    th = len(lines) * size * 1.25
    text(x + 6, y + (h - th) / 2, w - 12, th, label, size=size)

BOX = {}  # key -> (x,y,w,h)
def place(fn, key, x, y, w, h, *a):
    BOX[key] = (x, y, w, h)
    fn(key, x, y, w, h, *a)

def center(k): x,y,w,h = BOX[k]; return (x+w/2, y+h/2)

def anchor(a, b):
    ax, ay, aw, ah = BOX[a]; bx, by, bw, bh = BOX[b]
    acx, acy = ax+aw/2, ay+ah/2; bcx, bcy = bx+bw/2, by+bh/2
    dx, dy = bcx-acx, bcy-acy
    if abs(dy) >= abs(dx):
        if dy > 0: return (acx, ay+ah, bcx, by)        # a above b
        else:      return (acx, ay,    bcx, by+bh)      # a below b
    else:
        if dx > 0: return (ax+aw, acy, bx, bcy)         # a left of b
        else:      return (ax, acy,    bx+bw, bcy)       # a right of b

def arrow(a, b, label="", dashed=False, thick=False, both=False):
    x1, y1, x2, y2 = anchor(a, b)
    e = {
        "id": f"a{nonce()}", "type": "arrow", "x": x1, "y": y1,
        "width": abs(x2-x1), "height": abs(y2-y1), "angle": 0,
        "strokeColor": "#343a40", "backgroundColor": "transparent",
        "fillStyle": "solid", "strokeWidth": 3 if thick else 1.5,
        "strokeStyle": "dashed" if dashed else "solid", "roughness": 1,
        "opacity": 100, "groupIds": [], "frameId": None, "roundness": {"type": 2},
        "seed": nonce(), "versionNonce": nonce(), "version": 1,
        "isDeleted": False, "boundElements": [], "updated": ms(), "link": None,
        "locked": False, "points": [[0, 0], [x2-x1, y2-y1]],
        "lastCommittedPoint": None, "startBinding": None, "endBinding": None,
        "startArrowhead": "arrow" if both else None, "endArrowhead": "arrow",
    }
    elements.append(e)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        text(mx-50, my-8, 100, 16, label, size=10, color="#5f3dc4")

# ---- zones (drawn first = behind) ----
place(rect, "zAPI", 470, 10, 300, 110, "api", True)
place(rect, "zHOST", 70, 190, 820, 150, "host", True)
place(rect, "zDEV0", 100, 470, 690, 360, "dev", True)
place(rect, "zDEV1", 980, 540, 210, 150, "dev", True)
text(480, 16, 280, 16, "API LAYER (Python)", size=12, color="#1971c2", align="left")
text(80, 196, 300, 16, "HOST — CPU process", size=12, color="#2f9e44", align="left")
text(110, 476, 400, 16, "DEVICE — GPU 0 · omni_entry megakernel", size=12, color="#e03131", align="left")
text(986, 546, 200, 16, "DEVICE — GPU 1 · peer", size=11, color="#e03131", align="left")

# ---- API ----
place(box, "M8", 500, 42, 240, 70, "M8 · DaemonClient\nsubmit/fetch · set_pipeline(model)\nupdate_config · on_metric", "api")

# ---- connectors (vertical bridges) ----
place(conn, "IPC", 530, 135, 180, 46, "IPC · UDS")

# ---- HOST row ----
place(box, "M7", 95, 225, 245, 95, "M7 · Control plane\nHostScheduler · IpcServer\nsafetensors loader + adapter", "host")
place(box, "M6", 365, 225, 215, 95, "M6 · Data plane\ninput q · DataFeeder\nResultStore · collector", "host")
place(box, "M5", 615, 225, 245, 95, "M5 · Multi-device agents\nDeviceAgent · MemcpyMonitor", "host")

# ---- pinned-mapped connectors band ----
place(conn, "TOK", 380, 385, 180, 50, "Token In/Out\n(pinned · ABI)")
place(conn, "HCQ", 575, 385, 175, 50, "HostCommandQueue\n(pinned)")
place(conn, "ERM", 660, 470, 165, 48, "ExpertRouterMap\n(pinned)")
place(conn, "ACT", 800, 360, 165, 50, "Action/MemcpyQ\n(pinned)")

# ---- DEVICE GPU0 ----
place(box, "M3", 470, 510, 250, 80, "M3 · Dynamic reconfig\nHostCommandDecoder\nPipelineDescriptor · RuntimeConfig", "dev")
place(box, "M1", 130, 510, 250, 80, "M1 · Compute pipeline\nJobIssuer · Workers\nScoreBoard+Watcher · Job/Q", "dev")
place(box, "M2", 130, 620, 250, 65, "M2 · Kernel library\nGEMM · FlashAttn · RMSNorm", "dev")
place(box, "M4", 470, 620, 250, 90, "M4 (*) CoordSystem — THESIS\nRequester/Provider/Trackers\ncondition + fulfillment regs", "dev")
place(box, "M0", 130, 740, 590, 65, "M0 · Memory substrate\nModelConfig · WeightPool · TensorDesc/arena · WeightRole", "dev")

# ---- GPU1 ----
place(box, "M4b", 995, 575, 180, 90, "M4' CoordSystem peer\n+ core stack", "dev")
place(conn, "P2P", 800, 600, 165, 56, "P2P CAS\nNVLink")

# ---- arrows ----
arrow("M8", "IPC", "req/resp", both=True)
arrow("IPC", "M7", both=True)
arrow("M7", "HCQ", "cmds"); arrow("HCQ", "M3", "decode")
arrow("M3", "M1", "descr/cfg")
arrow("M3", "M0", "", dashed=True)
arrow("M7", "M0", "weights@load", thick=True)
arrow("M6", "TOK", "", both=True); arrow("TOK", "M1", "in/out", both=True)
arrow("M0", "M1", "dims/ptrs", dashed=True)
arrow("M0", "M2", "", dashed=True)
arrow("M0", "M4", "expert wts", dashed=True)
arrow("M1", "M2", "dispatch", both=True)
arrow("M1", "M4", "hotspot")
arrow("M4", "P2P", "migrate"); arrow("P2P", "M4b", both=True)
arrow("M4", "ACT", "action"); arrow("ACT", "M5", "DMA")
arrow("M5", "M0", "peer-copy", dashed=True)
arrow("M4", "ERM", "routing"); arrow("ERM", "M6", "target")

doc = {
    "type": "excalidraw", "version": 2, "source": "tapid-gen",
    "elements": elements,
    "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"},
    "files": {},
}
out = "doc/tapid_modules.excalidraw"
with open(out, "w") as f:
    json.dump(doc, f, indent=2)
print(f"wrote {out}  ({len(elements)} elements)")
