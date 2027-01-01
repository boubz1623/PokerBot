"""Rebuild the study images and CSV from the versioned matchup matrix."""
import csv
from functools import lru_cache
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parents[1]))
RANKS = 'AKQJT98765432'
HANDS = [RANKS[min(r,c)] + RANKS[max(r,c)] + ('s' if r<c else 'o' if r>c else '')
         for r in range(13) for c in range(13)]
INDEX = {h: i for i,h in enumerate(HANDS)}
WEIGHT = np.array([6 if len(h)==2 else 4 if h.endswith('s') else 12 for h in HANDS])
ONES = np.ones(169)
ZERO = np.zeros(169)
STACK = 100


def hand_set(spec):
    """22+ means all pairs, K9s+ means K9s through KQs."""
    result = set()
    for token in spec.split():
        base = token.rstrip('+')
        assert base in INDEX, token
        if not token.endswith('+'):
            result.add(base)
        elif len(base)==2:
            result.update(r+r for r in RANKS[:RANKS.index(base[0])+1])
        else:
            result.update(base[0]+r+base[2] for r in
                          RANKS[RANKS.index(base[0])+1:RANKS.index(base[1])+1])
    return result


def mix(*bands):
    """A list of (percent, hands) bands. Later, narrower bands override earlier ones."""
    out = ZERO.copy()
    for percent, spec in bands:
        for hand in hand_set(spec):
            out[INDEX[hand]] = percent / 100
    return out


def matchups():
    with (BASE/'source/equity.csv').open(encoding='ascii') as source:
        rows = list(csv.reader(source))
    assert rows[0][1:] == HANDS and [r[0] for r in rows[1:]] == HANDS
    eq = np.array([r[1:] for r in rows[1:]], dtype=float)
    assert np.allclose(eq + eq.T, 1) and 0 <= eq.min() <= eq.max() <= 1
    combos = [[] for _ in HANDS]
    for a, b in combinations(range(52), 2):
        x, y = sorted((a//4,b//4))
        key = RANKS[x]+RANKS[y]+('' if x==y else 's' if a%4==b%4 else 'o')
        combos[INDEX[key]].append((a,b))
    live = np.array([[sum(a not in row[0] and b not in row[0] for a,b in col)
                      for col in combos] for row in combos])
    assert all(live.sum(axis=1)==1225) and WEIGHT.sum()==1326
    assert np.array_equal(live * WEIGHT[:,None], live.T * WEIGHT)
    return eq, live


EQUITY, LIVE = matchups()
CHARTS = []


def chart(key, title, line, path, reach, *, raise_to=0, aggressive=ZERO,
          passive=ZERO, free=False, opponent=None, opponent_label=''):
    # Hero reach is conditional on their own previous actions. The opponent's
    # frequencies are for computing showdown equity, not private information.
    threshold = values = None
    if opponent is not None:
        invested = path[-2] if len(path)>1 else 1
        threshold = (STACK - invested) / (2 * STACK)
        values = ((EQUITY*LIVE) @ opponent) / (LIVE @ opponent)
        passive = (values >= threshold).astype(float)
    if free:
        passive = ONES-aggressive
    p = np.stack((1-passive-aggressive, passive, aggressive), axis=1)
    assert p.min() >= -1e-8 and np.allclose(p.sum(axis=1),1), key
    p = np.rint(p*100).astype(int)
    p[:,1] = 100-p[:,0]-p[:,2]
    assert p.min() >= 0
    p[reach==0] = 0
    assert np.array_equal(p.sum(axis=1), 100*(reach>0))
    CHARTS.append(dict(key=key, title=title, line=line, path=path, reach=reach,
                       amounts=raise_to, probs=p, free=free, cutoff=threshold,
                       equity=values, model=opponent_label, opponent=opponent))
    return p/100


# Percentages below are authored starting points, not an imported solver solution.
# Opening: commit 3 BB, complete to 1 BB, or fold. Protect limps with some premiums.
opening = mix((100, '22+ A2s+ K2s+ Q2s+ J2s+ T2s+ 92s+ 82s+ 72s+ 62s+ 52s+ 42s+ 32s '
                   'A2o+ K2o+ Q2o+ J4o+ T5o+ 95o+ 85o+ 75o+ 65o 54o'),
              (90, 'J2s J3s T2s T3s 92s 93s 82s 83s 72s 73s 62s 63s 52s 42s 32s '
                   'K2o K3o Q2o Q3o Q4o J4o J5o T5o 95o 85o 75o 65o 54o'),
              (55, 'J2o J3o T3o T4o 93o 94o 84o 74o 64o 53o 43o 32o'),
              (20, 'T2o 92o 83o 73o 63o 52o 42o'))
limping = mix((10,'22+ A2s+ K2s+ Q2s+ J2s+ T2s+ 92s+ 82s+ 72s+ 62s+ 52s+ 42s+ 32s '
                  'A2o+ K2o+ Q2o+ J4o+ T5o+ 95o+ 85o+ 75o+ 65o 54o'),
              (5,'TT+ AJs+ AQo+ KQs'),
              (0,'AKo AQs A5s'),
              (20,'22 33 44 A2o A3o K2o K3o K4o K5o Q2o Q3o Q4o Q5o Q6o J4o J5o J6o '
                  'T5o T6o 95o 96o 85o 86o 75o 76o 65o 54o'),
              (40,'J2s J3s T2s T3s 92s 93s 82s 83s 72s 73s 62s 63s 52s 42s 32s '
                  'J2o J3o T3o T4o 93o 94o 84o 74o 64o 53o 43o 32o'),
              (20,'T2o 92o 83o 73o 63o 52o 42o'))
chart('01_button_open','Button first to act','SB posts 0.5   /   BB posts 1',(),ONES,
      raise_to=3, aggressive=opening-limping,passive=limping)
raised = opening-limping

# Big blind vs limp; check is always free.
iso = mix((100,'66+ A8s+ A9o+ K9s+ KTo+ QTs+ QJo JTs'),
          (75,'22 33 44 55 A2s A3s A4s A5s A6s A7s A5o A6o A7o A8o K6s K7s K8s K8o K9o '
              'Q8s Q9s QTo J8s J9s JTo T8s T9s 98s 87s 76s 65s 54s'),
          (60,'A2o A3o A4o K2s K3s K4s K5s K5o K6o K7o Q5s Q6s Q7s Q8o Q9o J6s J7s '
              'J8o J9o T7s T9o 97s 86s 75s 64s 53s 43s'),
          (40,'K2o K3o K4o Q2s Q3s Q4s Q6o Q7o J5s J7o T6s T8o 98o 87o 76o 65o'))
chart('02_bb_vs_limp','Big blind vs. limp','BTN calls to 1   /   BB acts',(1,),ONES,
      raise_to=3, aggressive=iso,free=True)

# BB vs opening raise. Continue frequency includes reraises, so the residual is calling.
def defend(size):
    keep = mix((100,'22+ A2s+ K2s+ Q5s+ J6s+ T6s+ 96s+ 85s+ 75s+ 64s+ 54s 43s '
                    'A2o+ K6o+ Q8o+ J8o+ T8o+ 98o'),
               (75,'K2o K3o K4o K5o Q7o J7o T7o 97o 87o 76o 65o 54o '
                   'Q2s Q3s Q4s J4s J5s T5s 95s 84s 74s 63s 53s 42s 32s'),
               (25,'Q5o Q6o J6o T6o 96o 86o 75o 64o J2s J3s T2s T3s T4s 93s 94s 83s 73s 52s'))
    fringe = hand_set('Q2o Q3o Q4o J4o J5o T5o 95o 85o 74o 63o 53o 43o 92s 82s 72s 62s')
    for i,h in enumerate(HANDS):
        if h in fringe:
            keep[i] = {2:0.7, 2.5:0.2, 3:0}[size]
        elif 0 < keep[i] < 1:
            keep[i] = max(0,min(1,keep[i]+(2.5-size)*0.65))
    raise_freq = mix((100,'TT+ AJs+ AQo+ KQs'),
                     (85,'77 88 99 A8s A9s ATs AJo ATo KTs KJs KQo QJs JTs A5s A4s'),
                     (60,'22 33 44 55 66 A2s A3s A6s A7s A7o A8o A9o K7s K8s K9s KTo KJo '
                         'Q8s Q9s QTs QJo J9s T9s 98s 87s 76s 65s 54s'),
                     (35,'A2o A3o A4o A5o K2s K3s K4s K5s K6s Q5s Q6s Q7s J7s J8s T7s T8s '
                         '96s 97s 86s 75s 64s 53s 43s K6o K7o Q8o J8o'),
                     (25,'K4o K5o Q6o Q7o J7o T7o T8o 97o 87o 76o 65o 54o Q4s J5s T6s 95s 84s 74s'))
    return keep, np.minimum(keep,raise_freq)


def vs_three(first):
    keep = mix((100,'44+ A2s+ K7s+ Q8s+ J8s+ T8s+ 97s+ 86s+ 75s+ 65s 54s A8o+ KTo+ QTo+ JTo'),
               (55,'22 33 K4s K5s K6s Q6s Q7s J7s T7s 96s 85s 74s 64s 53s 43s '
                   'A4o A5o A6o A7o K9o Q9o J9o T9o 98o'),
               (15,'A2o A3o K8o Q8o J8o T8o 87o 76o 65o K2s K3s Q4s Q5s J6s T6s 95s 84s 63s 32s'))
    for i, rate in enumerate(keep):
        if 0 < rate < 1:
            keep[i] = min(1,rate+(3-first)*0.15)
    reraise = mix((100,'KK+'),(85,'QQ AKs AKo'),(65,'JJ AQs A5s A4s'),
                  (55,'TT AQo AJs ATs A3s A2s KQs KJs KTs'),
                  (35,'99 88 AJo ATo KQo A9s A8s K9s K8s QJs QTs JTs T9s 98s 87s 76s 65s 54s'))
    return keep, np.minimum(keep,reraise)


def vs_isolation(size):
    # Responding to a raise after completing the small blind costs less.
    keep = np.maximum(vs_three(size)[0], mix((75, 'K2o+ Q5o+ J6o+ T6o+ 96o+ 86o+ 75o+ 65o 54o '
                                                  'Q2s+ J2s+ T2s+ 92s+ 82s+ 72s+ 62s+ 52s+ 42s+ 32s')))
    re = np.minimum(keep, mix((100,'QQ+ AKs AKo'), (65,'99 TT JJ AQs AQo AJs'),
                              (35,'88 77 ATs A5s A4s KQs AJo KQo 98s 87s 76s 65s 54s')))
    return keep, re

# The BB can jam for value or as a low-frequency blocker bluff after a 4-bet.
continue_four = mix((100,'TT+ AQs+ AKo'), (90,'99 AJs KQs AQo'),
                    (60,'88 77 ATs KJs QJs'), (40,'66 A5s A4s KTs JTs T9s 98s'),
                    (25,'55 AJo KQo A9s A8s A7s A6s A3s A2s K9s QTs J9s 87s 76s 65s 54s'))
shove = mix((100,'KK+ QQ AKs'), (90,'AKo'), (65,'JJ'),
            (35,'TT AQs A5s'), (25,'A4s AQo'), (15,'99 A3s A2s'))
wide_shove = mix((100, '66+ A8s+ ATo+ KQs KJs'), (50,'22 33 44 55 A2s A3s A4s A5s A6s A7s A9o KQo QJs'))
tight_shove = mix((100, 'JJ+ AKs AKo'), (50, 'TT AQs'), (25, 'A5s A4s'))
three_shove = mix((100,'99+ AQs+ AKo'), (50,'77 88 AJs AQo A5s A4s'), (25,'66 ATs KQs A3s'))

chart('03_bb_vs_open_3','Big blind vs. a 3 BB open','BTN raises to 3   /   BB acts',(3,),ONES,
      raise_to=9, aggressive=defend(3)[1], passive=defend(3)[0]-defend(3)[1])
def branch(number, start, path, first_reach, second_reach, label):
    # First player in this line raised to x. Other player raises pot to 3x.
    # First player raises pot again to 9x. Only a shove remains in our abstraction.
    x = path[-1]
    three, four = 3*x, 9*x
    who = ('BTN','BB') if len(path)%2 else ('BB','BTN')
    names = ('3-bet','4-bet','5-bet') if path[0]!=1 else ('re-raise','4-bet','5-bet')
    keep, re = vs_three(x)
    path3 = (*path,three)
    chart(f'{number:02}_{start}_vs_{three:g}', f'{who[0]} vs. {three:g} BB {names[0]}',
          f'{label}   /   {who[1]} raises to {three:g}',path3,first_reach,
          raise_to=four, aggressive=re, passive=keep-re)
    path4 = (*path3,four)
    caption = f'{label}   /   {who[1]} to {three:g}   /   {who[0]} to {four:g}'
    chart(f'{number+1:02}_{start}_vs_{four:g}', f'{who[1]} vs. {four:g} BB {names[1]}',
          caption,path4,second_reach, raise_to=100, aggressive=shove,passive=np.maximum(continue_four-shove,0))
    chart(f'{number+2:02}_{start}_vs_jam',f'{who[0]} vs. a 100 BB {names[2]} shove',
          caption+f'   /   {who[1]} jams',(*path4,100),first_reach*re,
          opponent=second_reach*shove,opponent_label=f'Linked to chart {number+1:02} and prior actions')
    # A human may skip the normal raise and go directly all in.
    chart(f'{number+3:02}_{start}_vs_4bet_jam', f'{who[1]} vs. a direct 4-bet shove',
          f'{label}   /   {who[1]} to {three:g}   /   {who[0]} jams', (*path3,100),
          second_reach,opponent=first_reach*tight_shove,opponent_label='Tight 4-bet shove')
    chart(f'{number+4:02}_{start}_vs_direct_jam', f'{who[0]} vs. a shove over {x:g} BB',
          f'{label}   /   {who[1]} jams',(*path,100),first_reach,
          opponent=three_shove, opponent_label='Reraise shove')

def limp_line(number, size, start):
    # The limper answers the isolation raise first. In the branch the BB is the first raiser.
    keep, re = vs_isolation(size)
    chart(f'{number:02}_btn_vs_iso{size:g}'.replace('.','_'), f'BTN vs. a {size:g} BB isolation raise',
          f'BTN limps   /   BB raises to {size:g}',(1,size),limping,
          raise_to=3*size, aggressive=re, passive=keep-re)
    branch(number+1,start,(1,size),iso,limping*re,f'BTN limps   /   BB to {size:g}')

branch(4,'open3',(3,),raised,defend(3)[1],'BTN to 3')
limp_line(9,3,'limp')
chart('15_bb_vs_open_jam','Big blind vs. an opening shove','BTN pushes 100 into the blinds',
      (100,),ONES,opponent=wide_shove,opponent_label='Opening shove')
chart('16_limp_vs_jam','Button vs. a shove over a limp','BTN limps   /   BB pushes 100',
      (1,100),limping,opponent=wide_shove,opponent_label='Opening shove')
# Smaller opens: use the same opening range in the counterfactual branch.
for number, size in [(17,2), (23,2.5)]:
    name = f'open{size:g}'.replace('.','_')
    keep, re = defend(size)
    chart(f'{number:02}_bb_vs_{name}', f'Big blind vs. a {size:g} BB open',
          f'BTN raises to {size:g}   /   BB acts',(size,),ONES,
          raise_to=3*size,aggressive=re,passive=keep-re)
    branch(number+1,name,(size,),raised,re,f'BTN to {size:g}')


# Alternative human isolation sizes. The bot itself uses the 3 BB chart.
for number, size in [(29,2), (35,3.5)]:
    limp_line(number,size,f'limp{size:g}'.replace('.','_'))


def fmt(amount):
    return f'{amount:g}' if amount else ''


def describe(c):
    return ['Fold', 'Check' if c['free'] else 'Limp' if not c['path'] else 'Call',
            'All-in' if c['amounts']==100 else 'Raise to '+fmt(c['amounts'])+' BB']


def slug(c):
    return c['key']+'.png'


def as_history(path):
    return ' '.join('limp' if amount==1 else 'raise:'+fmt(amount) for amount in path)


def export():
    header = ['chart_id','actor','history_bb','hand','reach_pct','fold_pct','check_pct',
              'call_pct','raise_pct','raise_to_bb','call_equity_pct','required_equity_pct',
              'opponent_model']
    with (BASE/'actions.csv').open('w',newline='',encoding='utf8') as f, \
         (BASE/'shove_ranges.csv').open('w',newline='',encoding='utf8') as ranges:
        out, villains = csv.writer(f), csv.writer(ranges)
        out.writerow(header)
        villains.writerow(['chart_id','model','opponent_hand','relative_weight'])
        for c in CHARTS:
            for i,hand in enumerate(HANDS):
                fold,flat,raise_freq = map(int,c['probs'][i])
                out.writerow([c['key'],'BB' if len(c['path'])%2 else 'BTN',
                              as_history(c['path']), hand, round(100*c['reach'][i],6),fold,
                              flat if c['free'] else 0, 0 if c['free'] else flat,raise_freq,
                              fmt(c['amounts']) if raise_freq else '',
                              '' if c['equity'] is None else round(100*c['equity'][i],5),
                              '' if c['cutoff'] is None else round(c['cutoff']*100,3),c['model']])
                if c['opponent'] is not None and c['opponent'][i]>0:
                    villains.writerow([c['key'], c['model'], hand, round(c['opponent'][i],8)])


def check_game():
    """Replay every scripted action in the actual project, including the 2.5 BB input."""
    from src.env.holdem_nl import NoLimitHoldem, Choice
    for c in CHARTS:
        assert c['probs'].shape == (169,3)
        assert np.all(c['probs'][c['reach']>0].sum(axis=1)==100)
        assert np.all(c['probs'][c['reach']==0]==0)
        if c['title'].startswith(('BB ', 'BTN ')):
            assert c['title'].split()[0] == ('BB' if len(c['path']) % 2 else 'BTN'), c['key']
        assert len(c['path']) == 0 or c['path'][-1] == 100 or c['amounts'] > c['path'][-1]
        actors = [step.split()[0] for step in c['line'].split('   /   ')]
        if c['path']:
            assert all(actor == ('BTN' if i%2==0 else 'BB') for i,actor in enumerate(actors)), c['line']
        for button in (0,1):
            game = NoLimitHoldem()
            obs = game.reset(seed=6,button=button)
            for amount in c['path']:
                game.step(Choice.CALL if amount==1 else obs.sized_move(int(2*amount)))
                assert not game.terminal and game.round == 0
                obs = game.observe(game.current_player)
            assert obs.player == (button ^ (len(c['path'])%2))
            if c['cutoff'] is not None:
                assert abs(c['cutoff'] - obs.to_call / (obs.pot + obs.to_call)) < 1e-9
            for name, freq in zip(describe(c), c['probs'].sum(0)):
                if freq:
                    assert any((move.amount == c['amounts']*2 if name.startswith(('Raise','All-in'))
                                else move.action.name == ('CALL' if name=='Limp' else name.upper()))
                               for move in obs.menu.values()), (c['key'], name, obs.menu)


def check_reach():
    """Reach is the product of the actor's own charted choices. A linked shove uses the shover's reach."""
    by_path = {c['path']: c for c in CHARTS}
    for c in CHARTS:
        expected = ONES.copy()
        for i in range(len(c['path']) % 2, len(c['path']), 2):
            # Alternate sizes reuse the charted range for that decision, as documented.
            earlier, amount = by_path[c['path'][:i]], c['path'][i]
            expected = expected * earlier['probs'][:, 1 if amount == 1 else 2] / 100
        assert np.allclose(expected, c['reach'], atol=0.011), c['key']
        if c['model'].startswith('Linked'):
            shover = by_path[c['path'][:-1]]
            assert np.allclose(c['opponent'], shover['reach'] * shover['probs'][:, 2] / 100,
                               atol=0.011), c['key']


def totals(c):
    return np.average(c['probs'],axis=0,weights=WEIGHT*c['reach'])


@lru_cache(maxsize=20)
def font(size,bold):
    for filename in (('segoeuib.ttf','DejaVuSans-Bold.ttf') if bold else ('segoeui.ttf','DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(filename,size)
        except OSError:
            pass
    raise RuntimeError('Install Segoe UI or DejaVu Sans to render the charts')

# Stripe length is action frequency. Inactive hands are never encoded as folds.
INK = '#172D3C'
SOFT = '#42596B'
PAPER = '#F6F8FA'
WHITE = '#FFFFFF'
GRAY = '#DEE5EB'
PALETTE = ['#F6DAD2', '#98DBC7', '#9ABBF5']
DARK = ['#B5402D', '#007959', '#2755A3']


def render(c):
    img = Image.new('RGB',(1440,1520),PAPER)
    draw = ImageDraw.Draw(img)

    def label(x,y,txt,pt=21,bold=False,fill=INK,anchor='lm'):
        draw.text((x,y),txt,font=font(pt,bold),anchor=anchor,fill=fill)

    index = c['key'][:2]
    label(58,50,'POKER RL     /     HEADS-UP NO-LIMIT     /     100 BB',22,True,'#176658')
    label(1380,50,f'PREFLOP     {index} / {len(CHARTS)}',21,True,SOFT,'rm')
    label(56,121,c['title'],50,True)
    label(59,187,c['line'],27,False,SOFT)

    actions = describe(c)
    used = [k for k in [2,1,0] if c['probs'][:,k].any()]
    aggs = totals(c)
    for j,k in enumerate(used):
        x = 62 + 410*j
        draw.rounded_rectangle((x,237,x+26,263),5,fill=PALETTE[k],outline=DARK[k],width=2)
        label(x+40,248,actions[k],23,True)
        label(x+360,248,f'{aggs[k]:.1f}%',23,True,DARK[k],'rm')
    left,top,w,h = 103,343,98,73
    for i,r in enumerate(RANKS):
        label(left+i*w+w/2,top-24,r,22,True,SOFT,'mm')
        label(left-27,top+i*h+h/2,r,22,True,SOFT,'mm')
    for i,hand in enumerate(HANDS):
        y,x = divmod(i,13)
        x,y = left+x*w,top+y*h
        p = c['probs'][i]
        live = c['reach'][i]>0
        draw.rectangle((x,y,x+w-3,y+h-3),fill=WHITE if live else GRAY)
        if not live:
            label(x+48,y+34,hand,22,False,'#8395A4','mm')
            continue
        active = [k for k in used if p[k]]
        if len(active)==1:
            draw.rectangle((x,y,x+w-3,y+h-3), fill=PALETTE[active[0]])
            label(x+48,y+34,hand,24,True,INK,'mm')
        else:
            start = x
            for k in active:
                end = start+round((w-2)*p[k]/100)
                if k==active[-1]:
                    end=x+w-2
                draw.rectangle((start,y,end-1,y+12),fill=PALETTE[k])
                start=end
            label(x+48,y+30,hand,22,True,INK,'mm')
            label(x+48,y+54,'/'.join(str(p[k]) for k in active),16,True,SOFT,'mm')
    label(60,1337,'Pairs on the diagonal    /    Suited above    /    Offsuit below    /    Gray = outside your prior range',23,True)
    if c['cutoff'] is not None:
        subtitle = f"Call needs {100*c['cutoff']:.2f}% equity.   Opponent: {c['model']}."
    else:
        subtitle = 'Mixed cells show percentages in stripe order. A solid cell means 100% of that action.'
    label(60,1388,subtitle,23,False,SOFT)
    draw.line((60,1430,1380,1430),fill='#BDC9D3',width=2)
    label(60,1470,'Study baseline v1   /   No rake   /   1 BB = 2 chips   /   Raise sizes are street totals',22,False,SOFT)
    label(1380,1470,'PokerBot',22,True,INK,'rm')
    img.save(BASE/'charts'/slug(c), optimize=True)


def index_page():
    titles = {1: 'Opening and main line', 9:'Limp line', 15:'Immediate jams',
              17:'Versus a 2 BB open', 23:'Versus a 2.5 BB open',
              29:'Limp then a 2 BB raise', 35:'Limp then a 3.5 BB raise'}
    lines = ["# Heads-up preflop charts at 100 BB",
             "",
             "Start with [01 · Button first to act](charts/01_button_open.png). "
             "If the button limps, go to [02 · Big blind vs. limp](charts/02_bb_vs_limp.png), "
             "then [09 · BTN vs. isolation raise](charts/09_btn_vs_iso3.png) if the big blind raises. "
             "If the button shoves, use [15 · Big blind vs. opening shove](charts/15_bb_vs_open_jam.png).",
             "",
             "These are **original study ranges** for two players with 200 chips each, 1/2 blinds, no ante and no rake. "
             "The button posts the small blind. The project uses a 3 BB opening raise. "
             "Raise amounts are totals for the street. A raise to 3 BB means 6 chips total.",
             "",
             "Each grid covers all 169 starting hands. Read a mixed cell from left to right in the order of its colored stripes. "
             "A gray cell means your earlier actions have zero frequency for that hand. "
             "Each percentage in the legend weights actual hand combinations and your prior actions.",
             "",
             "The non-all-in mixes and the decisions to shove are hand-designed. "
             "Calls facing all-ins use simulated showdown equity against a specified opponent range. "
             "See [assumptions and sources](method.md) before using them as training targets.",
             "",
             "[Action frequencies (CSV)](actions.csv) · [Shove assumptions (CSV)](shove_ranges.csv)",
             ""]
    for j,c in enumerate(CHARTS,1):
        if j in titles:
            lines.extend(['## '+titles[j], '', '| Chart | Earlier actions in BB | Options |',
                          '| --- | --- | --- |'])
        choices = ' / '.join(name for name,total in zip(describe(c),c['probs'].sum(0)) if total)
        lines.append(f"| [{j:02} · {c['title']}](charts/{slug(c)}) | {c['line'].replace('   /   ', ' → ')} | {choices} |")
        if j+1 in titles:
            lines.append('')
    (BASE/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == '__main__':
    check_game()
    check_reach()
    assert len({c['key'] for c in CHARTS}) == len(CHARTS)
    assert len({c['path'] for c in CHARTS}) == len(CHARTS)
    export()
    index_page()
    for c in CHARTS:
        print(c['key'], totals(c).round(1))
        render(c)
