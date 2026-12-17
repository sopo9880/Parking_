"""Render only the self-contained TR01 page and its invented examples."""
from config_tr import OUT
from render_dw import run
from exhibit_tr import html

if __name__=='__main__':
    run(OUT,'TR01',html)
