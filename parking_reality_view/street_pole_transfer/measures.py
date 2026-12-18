def metrics(c):
 tp,fp,fn=c;return [tp/max(1,tp+fp+fn),tp/max(1,tp+fp),tp/max(1,tp+fn)]
