# Preserve all frozen observation-module digests; replace only the aggregate formatter.
from crp_aggregate import calc
import study
if __name__=='__main__':
 study.calc=calc
 study.score()

