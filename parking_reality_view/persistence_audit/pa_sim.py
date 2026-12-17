"""Small, synthetic input. This is a unit demonstration of the gate, NOT detector accuracy."""
CAR, SIGN = (56, 40, 128, 120), (190, 50, 262, 110)
EXPECTED = [(2, 2, 1), (2, 2, 1), (0, 2, 1), (0, 1, 0)]


def verify():
    import numpy as np
    from pa_core import Panel
    memory = Panel()
    counts = []
    for t in range(4):
        frame = np.full((160,320),44,np.uint8)
        # A drawn car and a stationary sign, both falsely supplied as "detections" at t0/t1.
        if t<3:
            frame[40:120,56:128] = 192
            frame[55:72,63:121] = 62
            frame[92:104,63:121] = 62
        frame[50:110,190:262] = 184
        for y in range(53,104,12):
            frame[y:y+6,195:257] = 83
        q = [list(b)+[.81,2] for b in (CAR,SIGN)] if t<2 else []
        arms,_ = memory.push(t,frame,q)
        counts.append((len(q),len(arms["T"]),int(t<3)))
        if t==3:
            assert arms["T"][0,:4].tolist()==list(SIGN)
    assert counts==EXPECTED
    return counts


if __name__=="__main__":
    print("Synthetic (observed, output, true cars)",verify())
