# Preserve all frozen observation-module digests; replace only the aggregate formatter.
import study,aggregate
if __name__=='__main__':
 study.calc=aggregate.calc
 study.score()

