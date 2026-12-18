def decide(has,appearance):
    return 'occupied' if has else 'clear' if appearance else 'withhold'
def transition_status(category):
    if category not in (0,1):raise ValueError('not a binary endpoint label')
    return 'transition' if category else 'stable'

