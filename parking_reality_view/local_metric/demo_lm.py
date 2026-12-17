"""Only ideal, hand-drawn toy geometry for an offline explanatory animation."""
from data_lm import REPORT,write
from metric import fit,map_points
from scene_lm import project
import numpy as np


def generate(tilt=.022):
    points=np.array([[x,y] for x in (-8,-2,4,10) for y in (-6,-3,0,3,6)],float)
    body=np.array([[-2.35,-1],[2.35,-1],[2.35,1],[-2.35,1]])
    lens=np.array([[23.,2.,0.],[0.,15.,0.],[0.,-tilt,1.]])
    quads=project(lens,points[:,None]+body)
    anchors=quads.mean(axis=1,keepdims=True)
    paths=np.array([[[-6,-6],[2,-6]],[[-6,6],[2,6]]],float)
    cases=[]
    for label,key,q in [("면적 하나","S",quads),("원근 복원","P",quads),
                        ("크기 편향","P",anchors+1.2*(quads-anchors))]:
        h=fit(q,key)
        z=map_points(h,project(lens,paths))
        lengths=np.linalg.norm(z[:,1]-z[:,0],axis=1)
        cases.append(dict(name=label,lengths=np.round(lengths,6).tolist()))
    if tilt==.022 and not np.allclose(cases[1]["lengths"],[8,8],atol=1e-4):
        raise ValueError("exact toy")
    return cases


if __name__=="__main__":
    print(generate())
    write(REPORT/"demo.json",{"mild":generate(),"strong":generate(.035)})
