"""Public river features, legal board enumeration and the learned first-raise correction."""

from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from phevaluator import evaluate_cards
import torch

from evaluate_policy import PolicyAgent
from decisions import ACTIONS
from slumbot import BIG_BLIND, POSITIONS
from slumbot_call_fold import public_cards
from slumbot_equity_forecast import card_ids
from turn_continuation_policy import native


CALL, RAISE = ACTIONS.index("call"), ACTIONS.index("raise")
FEATURES = ("intercept","equity","equity_squared","log_price","log_pot","pot_odds","opponent_raise",
            "button","prior_aggression","flush_board","paired_board","equity_price","equity_raise",
            "equity_position","price_raise","equity_aggression")
PAIRS = np.array(list(combinations(range(47),2)),dtype=np.int16)
INCIDENT = np.array([np.flatnonzero((PAIRS==i).any(axis=1)) for i in range(47)])
PAIR_ID = np.zeros((47,47),dtype=np.int16)
PAIR_ID[PAIRS[:,0],PAIRS[:,1]] = PAIR_ID[PAIRS[:,1],PAIRS[:,0]] = np.arange(len(PAIRS))


@lru_cache(maxsize=32)
def enumerate_board(board):
    """Rank all 1081 pairs and count showdown shares against 990 blocker-compatible pairs."""
    if len(board)!=5 or len(set(board))!=5 or min(board)<0 or max(board)>=52:
        raise ValueError("Invalid river board")
    deck=np.array(sorted(set(range(52))-set(board)),dtype=np.uint8)
    ranks=np.fromiter((evaluate_cards(*board,int(a),int(b)) for a,b in deck[PAIRS]),dtype=np.int16,count=len(PAIRS))
    ordered=np.sort(ranks)
    wins=len(ranks)-np.searchsorted(ordered,ranks,side="right")
    ties=np.searchsorted(ordered,ranks,side="right")-np.searchsorted(ordered,ranks)
    for ids in INCIDENT:
        values=ranks[ids]
        available=np.sort(values)
        right=np.searchsorted(available,values,side="right")
        wins[ids]-=len(ids)-right
        ties[ids]-=right-np.searchsorted(available,values)
    # Each holding was subtracted twice from its own ties.
    return deck,ranks,(2*wins+ties+1).astype(np.uint16)


def line_context(state):
    price=(max(state.bets)-state.bets[state.actor])/BIG_BLIND
    opponent=POSITIONS[1-state.actor]
    aggression=sum(a["position"]==opponent and a["street"] in ("flop","turn") and
                   a["action_kind"] in ("bet","raise") for a in state.history)
    return {"price":price,"pot":state.pot/BIG_BLIND,"opp_raise":int(state.history[-1]["action_kind"]=="raise"),
            "button":state.actor,"aggression":min(aggression,3)}


def eligible(state):
    return state.street==3 and "raise" in state.legal_actions() and not any(
        a["street"]=="river" and a["position"]==POSITIONS[state.actor] and a["action_kind"]=="raise"
        for a in state.history)


def board_flags(board):
    return int(max(np.bincount(np.asarray(board)%4))>=3), int(len(set(c//4 for c in board))<5)


def public_cards_features(hero, board):
    if len(hero)!=2 or len(set(hero)|set(board))!=7 or any(not 0<=c<52 for c in hero):
        raise ValueError("Expected two distinct hole cards outside the river board")
    deck,ranks,equities=enumerate_board(tuple(sorted(board)))
    a,b=np.searchsorted(deck,hero)
    idx=PAIR_ID[a,b]
    flush,paired=board_flags(board)
    return {"equity":int(equities[idx])/1980,"hero_rank":int(ranks[idx]),"flush":flush,"paired":paired}


def feature_matrix(rows):
    e=2*np.asarray(rows["equity"])-1
    price,pot=np.asarray(rows["price"]),np.asarray(rows["pot"])
    p=np.log1p(price)/4
    raise_,button,aggr=rows["opp_raise"],rows["button"],np.asarray(rows["aggression"])/3
    return np.column_stack((np.ones_like(e),e,e*e,p,np.log1p(pot)/5,price/(pot+price),raise_,button,aggr,
                            rows["flush"],rows["paired"],e*p,e*raise_,e*button,p*raise_,e*aggr))


def fraction(x,model):
    # Target units are gains in BB divided by 10 BB plus the final pot after a flat.
    return .8*np.clip((x@np.asarray(model["coef"]))/0.2,0,1)


class RiverRaisePolicy(PolicyAgent):
    def __init__(self,parent,model):
        super().__init__(parent.policy_network,parent.all_in_head)
        if (tuple(model["features"])!=FEATURES or np.shape(model["coef"])!=(len(FEATURES),)
                or not np.isfinite(model["coef"]).all()):
            raise ValueError("Invalid first-raise model")
        self.parent,self.model=parent,model

    def replacement(self,state,hero,board):
        public={**line_context(state),**public_cards_features(card_ids(hero),card_ids(board))}
        x=feature_matrix({k:[v] for k,v in public.items()})
        return float(fraction(x,self.model)[0])

    def action_logits(self,info):
        logits=self.parent.action_logits(info)
        if info.street!="river" or "raise" not in info.legal_actions:
            return logits
        state=native(info)
        if not eligible(state):
            return logits
        f=self.replacement(state,*public_cards(info))
        if f==0:
            return logits
        p=logits.softmax(0)
        moved=p[RAISE]*f
        out=p.clone()
        out[CALL]+=moved
        out[RAISE]-=moved
        return out.log()


def load_candidate(path):
    from run_supervised_confirmation import FIT, policy
    from run_river_consistency import sha
    m=json.loads(Path(path).read_bytes())
    if m["format"]!="first-river-raise-curriculum-v1" or m["parent_sha256"]!=sha(FIT/"supervised.json"):
        raise ValueError("Unexpected candidate lineage")
    return RiverRaisePolicy(policy(),m)
