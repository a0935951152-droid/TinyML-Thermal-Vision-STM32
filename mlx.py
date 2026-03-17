# mlx.py
# Pure-Python MLX90640 math for SparkFun raw stream: EEPROM(832) + Frame(834)
# No numpy. Designed for stability and PC-side processing.

import math

def _u16(x): return x & 0xFFFF

def _s16(x):
    x = _u16(x)
    return x - 65536 if x > 32767 else x

def _root4(x):
    if x <= 0.0:
        return 0.0
    return math.sqrt(math.sqrt(x))

class MLX90640:
    def __init__(self):
        self.ready = False
        self.ee = None
        self.p = {}

        # per-pixel arrays (flat 768)
        self.offset = [0] * 768
        self.alpha  = [1e-7] * 768
        self.kta    = [0.0] * 768
        self.kv     = [0.0] * 768

    def setup(self, ee_words):
        ee = [_u16(x) for x in ee_words]
        self.ee = ee

        def ee_reg(addr):
            i = addr - 0x2400
            return ee[i] if 0 <= i < 832 else 0

        p = {}

        # Vdd params
        ee2433 = ee_reg(0x2433)
        kVdd = (_s16((ee2433 & 0xFF00) >> 8)) * 32
        vdd25 = ((ee2433 & 0x00FF) - 256) * 32 - 8192
        p["kVdd"] = kVdd if kVdd != 0 else 1
        p["vdd25"] = vdd25

        # PTAT / Ta params
        ee2432 = ee_reg(0x2432)
        kvPTAT = (ee2432 & 0xFC00) >> 10
        if kvPTAT > 31: kvPTAT -= 62
        kvPTAT /= 4096.0

        ktPTAT = ee2432 & 0x03FF
        if ktPTAT > 511: ktPTAT -= 1022
        ktPTAT /= 8.0

        p["kvPTAT"] = kvPTAT
        p["ktPTAT"] = ktPTAT if ktPTAT != 0 else 1e-6
        p["vPTAT25"] = _s16(ee_reg(0x2431))

        ee2410 = ee_reg(0x2410)
        p["alphaPTAT"] = ((ee2410 & 0xF000) >> 12) / 4.0 + 8.0

        # Gain / resolution
        p["gainEE"] = _s16(ee_reg(0x2430))
        p["resolutionEE"] = (ee_reg(0x2438) & 0x3000) >> 12

        # tgc / ksTa
        ee243C = ee_reg(0x243C)
        tgc = (ee243C & 0x00FF)
        if tgc > 127: tgc -= 256
        p["tgc"] = tgc / 32.0

        ksTa_raw = (ee243C & 0xFF00) >> 8
        if ksTa_raw > 127: ksTa_raw -= 256
        ksTa_scale = (ee_reg(0x243D) & 0x000F) + 8
        p["ksTa"] = ksTa_raw / float(1 << ksTa_scale)

        # ksTo / ct
        ee243E = ee_reg(0x243E)
        ee243F = ee_reg(0x243F)
        def _s8(x): return x-256 if x > 127 else x
        ksTo1 = _s8(ee243E & 0x00FF)
        ksTo2 = _s8((ee243E & 0xFF00) >> 8)
        ksTo3 = _s8(ee243F & 0x00FF)
        ksTo4 = _s8((ee243F & 0xFF00) >> 8)
        ksTo_scale = (ee243F & 0x000F) + 8
        p["ksTo"] = [
            ksTo1 / float(1 << ksTo_scale),
            ksTo2 / float(1 << ksTo_scale),
            ksTo3 / float(1 << ksTo_scale),
            ksTo4 / float(1 << ksTo_scale),
        ]

        # CP offsets/alpha
        p["cpOffset0"] = _s16(ee_reg(0x243A))
        p["cpOffset1"] = _s16(ee_reg(0x243B))

        ee2439 = ee_reg(0x2439)
        alphaScale = ((ee_reg(0x2420) & 0xF000) >> 12) + 27
        cpAlpha0 = (ee2439 & 0x03FF) / float(1 << alphaScale)
        ratio = (ee2439 & 0xFC00) >> 10
        if ratio > 31: ratio -= 64
        cpAlpha1 = cpAlpha0 * (1.0 + ratio / 128.0)
        p["cpAlpha0"] = cpAlpha0
        p["cpAlpha1"] = cpAlpha1

        # kv/kta scales
        kvtaScale = ee_reg(0x2438)
        kvScale = (kvtaScale & 0x0F00) >> 8
        ktaScale = (kvtaScale & 0x000F) + 8

        ktaCP = ee_reg(0x243A) & 0x00FF
        if ktaCP > 127: ktaCP -= 256
        kvCP = (ee_reg(0x243A) & 0xFF00) >> 8
        if kvCP > 127: kvCP -= 256
        p["cpKta"] = ktaCP / float(1 << ktaScale)
        p["cpKv"]  = kvCP  / float(1 << kvScale) if kvScale >= 0 else 0.0

        # -------- per-pixel offset --------
        offsetRef = _s16(ee_reg(0x2411))
        occScale = ee_reg(0x2412)
        occRowScale = (occScale & 0x0F00) >> 8
        occColScale = (occScale & 0x00F0) >> 4
        occRemScale = (occScale & 0x000F)

        occRow = [0]*24
        occCol = [0]*32
        for r in range(24):
            w = ee_reg(0x2413 + (r//4))
            nib = (w >> (4*(r%4))) & 0xF
            if nib > 7: nib -= 16
            occRow[r] = nib
        for c in range(32):
            w = ee_reg(0x2419 + (c//4))
            nib = (w >> (4*(c%4))) & 0xF
            if nib > 7: nib -= 16
            occCol[c] = nib

        # -------- per-pixel alpha --------
        alphaRef = ee_reg(0x2421)
        accScale = ee_reg(0x2420)
        accRowScale = (accScale & 0x0F00) >> 8
        accColScale = (accScale & 0x00F0) >> 4
        accRemScale = (accScale & 0x000F)
        alphaScale2 = ((accScale & 0xF000) >> 12) + 30

        accRow = [0]*24
        accCol = [0]*32
        for r in range(24):
            w = ee_reg(0x2422 + (r//4))
            nib = (w >> (4*(r%4))) & 0xF
            if nib > 7: nib -= 16
            accRow[r] = nib
        for c in range(32):
            w = ee_reg(0x2428 + (c//4))
            nib = (w >> (4*(c%4))) & 0xF
            if nib > 7: nib -= 16
            accCol[c] = nib

        # kv/kta per-pixel (lightweight; stable enough for contour/classification)
        for px in range(768):
            w = ee_reg(0x2436 + (px // 4))
            nib = (w >> (4*(px % 4))) & 0xF
            if nib > 7: nib -= 16
            self.kta[px] = nib / float(1 << ktaScale)
            self.kv[px]  = nib / float(1 << kvScale) if kvScale >= 0 else 0.0

        # main pixel table
        for r in range(24):
            for c in range(32):
                px = r*32 + c
                w = ee_reg(0x2440 + px)

                off6 = (w & 0xFC00) >> 10
                if off6 > 31: off6 -= 64
                self.offset[px] = (offsetRef
                                   + (occRow[r] << occRowScale)
                                   + (occCol[c] << occColScale)
                                   + (off6 << occRemScale))

                a6 = (w & 0x03F0) >> 4
                alpha_pix = (alphaRef
                             + (accRow[r] << accRowScale)
                             + (accCol[c] << accColScale)
                             + (a6 << accRemScale))
                a = alpha_pix / float(1 << alphaScale2)
                self.alpha[px] = a if a != 0.0 else 1e-7

        self.p = p
        self.ready = True

    def calc_to(self, frame_words, emissivity=0.95):
        if not self.ready:
            return [0.0]*768, 0.0

        f = [_u16(x) for x in frame_words]
        p = self.p

        # Vdd
        vdd_raw = _s16(f[810])
        res_ram = (f[832] & 0x0C00) >> 10
        diff = int(p["resolutionEE"]) - int(res_ram)
# res_corr = 2^(diff). diff<0 means divide.
        if diff >= 0:
            res_corr = float(1 << diff)
        else:
            res_corr = 1.0 / float(1 << (-diff))

        vdd = (res_corr * vdd_raw - p["vdd25"]) / float(p["kVdd"]) + 3.3

        # Ta
        v_ptat = _s16(f[800])
        v_be   = _s16(f[768])
        alphaPTAT = p["alphaPTAT"]
        denom = float(v_ptat * alphaPTAT + v_be)
        if denom == 0.0:
            denom = 1e-6
        v_ptat_art = (v_ptat / denom) * (1 << 18)
        ta = (v_ptat_art / float(1.0 + p["kvPTAT"] * (vdd - 3.3)) - p["vPTAT25"]) / float(p["ktPTAT"]) + 25.0

        # Gain
        gain_raw = _s16(f[778])
        if gain_raw == 0:
            gain_raw = 1
        gain = p["gainEE"] / float(gain_raw)

        # CP
        cp0 = _s16(f[776]) * gain
        cp1 = _s16(f[808]) * gain
        bcp = (1.0 + p["cpKta"] * (ta - 25.0)) * (1.0 + p["cpKv"] * (vdd - 3.3))
        cp0_ir = cp0 - p["cpOffset0"] * bcp
        cp1_ir = cp1 - p["cpOffset1"] * bcp

        # OPENAIR
        tr = ta - 8.0
        ta4 = (ta + 273.15) ** 4
        tr4 = (tr + 273.15) ** 4
        tar = tr4 - (tr4 - ta4) / emissivity

        ks = p["ksTo"][1]
        tgc = p["tgc"]

        out = [0.0]*768
        for px in range(768):
            r = px // 32
            c = px % 32
            pattern = (r + c) & 1

            ir = _s16(f[px]) * gain
            b = (1.0 + self.kta[px] * (ta - 25.0)) * (1.0 + self.kv[px] * (vdd - 3.3))
            ir_os = ir - self.offset[px] * b

            ir_em = ir_os / emissivity
            cp_ir = cp0_ir if pattern == 0 else cp1_ir
            ir_tgc = ir_em - tgc * cp_ir

            alpha_comp = self.alpha[px] * (1.0 + p["ksTa"] * (ta - 25.0))
            if alpha_comp <= 0.0:
                out[px] = ta
                continue

            sx = ks * _root4((alpha_comp**3) * ir_tgc + (alpha_comp**4) * tar)
            denom2 = alpha_comp * (1.0 - ks * 273.15) + sx
            if denom2 == 0.0:
                out[px] = ta
                continue

            to = _root4((ir_tgc / denom2) + tar) - 273.15
            if not (to == to):  # NaN guard
                to = ta
            out[px] = to

        return out, ta


_driver = MLX90640()

def setup(ee_words):
    _driver.setup(ee_words)

def get_to(frame_words, emissivity=0.95):
    return _driver.calc_to(frame_words, emissivity=emissivity)
