import random
from typing import List, Tuple, Optional
import torch
import numpy as np
import math
from torch import nn
from gfn.env import DiscreteEnv
from gfn.states import DiscreteStates
from gfn.actions import Actions

from alphagen.data.tokens import *
from alphagen.data.tree import ExpressionBuilder, OutOfDataRangeError
from ..config import *
from ..alpha_pool import AlphaPoolGFN
from ..preprocessors import IntegerPreprocessor

class GFNEnvCore(DiscreteEnv):
    def __init__(self, pool: AlphaPoolGFN, 
                 encoder: nn.Module = None, 
                 device: torch.device = torch.device('cuda:0'), 
                 mask_dropout_prob: float = 0.1,
                 ssl_weight: float = 0.1,
                 nov_weight: float = 0.1):
        self.pool = pool
        self.encoder = encoder
        self.mask_dropout_prob = mask_dropout_prob
        self.ssl_weight = ssl_weight
        self.nov_weight = nov_weight
        self.builder = ExpressionBuilder()
        
        self.beg_token = [BEG_TOKEN]
        self.operators = [OperatorToken(op) for op in OPERATORS]
        self.features = [FeatureToken(feat) for feat in FEATURES]
        self.delta_times = [DeltaTimeToken(dt) for dt in DELTA_TIMES]
        self.constants = [ConstantToken(c) for c in CONSTANTS]
        self.sep_token = [SEP_TOKEN]
        self.action_list: List[Token] = self.beg_token + self.operators + self.features + self.delta_times + self.constants + self.sep_token
        self.id_to_token_map = {i: token for i, token in enumerate(self.action_list)}
        n_actions = len(self.action_list)
        print(self.token_to_id_map)
        s0 = torch.tensor([self.token_to_id_map[BEG_TOKEN]] + [-1] * (MAX_EXPR_LENGTH - 1), dtype=torch.long, device=device)
        # Sink state: a special state that represents completed trajectories
        # We use -2 to distinguish it from the padding value -1
        sf = torch.full((MAX_EXPR_LENGTH,), self.token_to_id_map[SEP_TOKEN], dtype=torch.long, device=device)
        preprocessor = IntegerPreprocessor(output_dim=MAX_EXPR_LENGTH)
        self._device = device
        self.preprocessor = preprocessor
        
        super().__init__(
            n_actions=n_actions,
            s0=s0,
            sf=sf,
            state_shape=(MAX_EXPR_LENGTH,),
            dummy_action=torch.tensor([-1], dtype=torch.long, device=device),
            exit_action=torch.tensor([self.token_to_id_map[SEP_TOKEN]], dtype=torch.long, device=device),
        )

    def make_states_class(self) -> type[DiscreteStates]:
        env = self

        class GFNEnvState(DiscreteStates):
            state_shape = (MAX_EXPR_LENGTH,)
            s0 = env.s0
            sf = env.sf
            n_actions = env.n_actions
            make_random_states = env.make_random_states

            @property
            def is_sink_state(self) -> torch.Tensor:
                valid_mask = self.tensor >= 0
                lengths = valid_mask.sum(dim=-1)
                last_indices = torch.clamp(lengths - 1, min=0)
                last_tokens = self.tensor.gather(-1, last_indices.unsqueeze(-1)).squeeze(-1)
                return (lengths > 0) & (last_tokens == env.token_to_id_map[SEP_TOKEN])

            @classmethod
            def make_sink_states(
                cls,
                batch_shape: tuple[int, ...],
                conditions: torch.Tensor | None = None,
                device: torch.device | None = None,
                debug: bool = False,
            ) -> DiscreteStates:
                device = env._device if device is None else device
                sink = torch.full((MAX_EXPR_LENGTH,), -1, dtype=torch.long, device=device)
                sink[0] = env.token_to_id_map[SEP_TOKEN]
                return cls(
                    sink.repeat(*batch_shape, 1),
                    conditions=conditions,
                    debug=debug,
                )

            def _compute_forward_masks(self) -> torch.Tensor:
                batch_masks = []
                for state_tensor in self.tensor:
                    builder = ExpressionBuilder()
                    token_ids = [tid.item() for tid in state_tensor if tid >= 0]
                    if len(token_ids) > 0 and token_ids[-1] == env.token_to_id_map[SEP_TOKEN]:
                        batch_masks.append([False] * self.n_actions)
                        continue

                    for token_id in token_ids[1:]:
                        builder.add_token(env.id_to_token_map[token_id])

                    valid_actions = [False] * self.n_actions
                    beg_offset = len(env.beg_token)
                    n_ops = len(env.operators)
                    n_features = len(env.features)
                    n_dts = len(env.delta_times)

                    for i, op_token in enumerate(env.operators):
                        valid_actions[beg_offset + i] = builder.validate(op_token)
                    for i, feature_token in enumerate(env.features):
                        valid_actions[beg_offset + n_ops + i] = builder.validate(feature_token)
                    for i, dt_token in enumerate(env.delta_times):
                        valid_actions[beg_offset + n_ops + n_features + i] = builder.validate(dt_token)
                    for i, const_token in enumerate(env.constants):
                        valid_actions[beg_offset + n_ops + n_features + n_dts + i] = builder.validate(const_token)

                    if len(token_ids) < MAX_EXPR_LENGTH:
                        if builder.is_valid():
                            valid_actions[-1] = True
                    else:
                        valid_actions[-1] = True

                    expr_length = len(token_ids)
                    length_based_dropout_prob = env.mask_dropout_prob * (expr_length / MAX_EXPR_LENGTH)
                    true_indices = [i for i in range(len(valid_actions) - 1) if valid_actions[i]]
                    if valid_actions[-1] and np.random.rand() < length_based_dropout_prob:
                        for idx in true_indices:
                            valid_actions[idx] = False

                    batch_masks.append(valid_actions)

                return torch.tensor(batch_masks, dtype=torch.bool, device=env._device)

            def _compute_backward_masks(self) -> torch.Tensor:
                batch_masks = []
                for state_tensor in self.tensor:
                    valid_tokens = [tid.item() for tid in state_tensor if tid >= 0]
                    valid_actions = [False] * (self.n_actions - 1)
                    if len(valid_tokens) > 0:
                        candidate = valid_tokens[-1]
                        if candidate == env.token_to_id_map[SEP_TOKEN] and len(valid_tokens) > 1:
                            candidate = valid_tokens[-2]
                        if candidate < len(valid_actions):
                            valid_actions[candidate] = True
                    batch_masks.append(valid_actions)
                return torch.tensor(batch_masks, dtype=torch.bool, device=env._device)

        return GFNEnvState

    @property
    def token_to_id_map(self):
        # The last action is the exit action
        mapping = {token: i for i, token in enumerate(self.action_list)}
        return mapping

    def set_encoder(self, encoder: nn.Module):
        self.encoder = encoder

    def tensor_to_tokens(self, tensor: torch.Tensor) -> List[Optional[Token]]:
        return [self.id_to_token_map.get(i.item()) for i in tensor]
        
    def step(self, states: DiscreteStates, actions: Actions) -> DiscreteStates:
        next_states = states.clone()
        for i, (state_tensor, action_id_tensor) in enumerate(zip(states.tensor, actions.tensor.squeeze(-1))):
            action_id = action_id_tensor.item()
            if self.id_to_token_map[action_id] == SEP_TOKEN:
                continue
            non_padded_len = int((state_tensor != -1).sum().item())
            if non_padded_len < MAX_EXPR_LENGTH:
                next_states.tensor[i, non_padded_len] = action_id
        next_states._invalidate_masks_cache()
        return next_states

    def backward_step(self, states: DiscreteStates, actions: Actions) -> DiscreteStates:
        previous_states = states.clone()
        for i, (state_tensor, action_id_tensor) in enumerate(zip(states.tensor, actions.tensor.squeeze(-1))):
            action_id = action_id_tensor.item()
            valid_ids = [tid.item() for tid in state_tensor if tid >= 0]
            if not valid_ids:
                continue
            last_id = valid_ids[-1]
            if last_id == self.token_to_id_map[SEP_TOKEN] and len(valid_ids) > 1:
                last_id = valid_ids[-2]
            if last_id != action_id:
                continue
            remove_index = len(valid_ids) - 1
            if valid_ids[-1] == self.token_to_id_map[SEP_TOKEN] and len(valid_ids) > 1:
                remove_index = len(valid_ids) - 2
            previous_states.tensor[i, remove_index] = -1
        previous_states._invalidate_masks_cache()
        return previous_states

    def _step(self, states: DiscreteStates, actions: Actions) -> DiscreteStates:
        if self.debug:
            assert states.batch_shape == actions.batch_shape
            assert len(states.batch_shape) == 1, "Batch shape must be 1 for the step method."

        valid_states_idx: torch.Tensor = ~states.is_sink_state
        if self.debug:
            assert valid_states_idx.shape == states.batch_shape
            assert valid_states_idx.dtype == torch.bool
            valid_actions = actions[valid_states_idx]
            valid_states = states[valid_states_idx]
            if not self.is_action_valid(valid_states, valid_actions):
                raise Exception("Some actions are not valid in the given states.")

        new_states = states.clone()
        new_valid_states_idx = valid_states_idx & ~actions.is_exit
        not_done_states = states[new_valid_states_idx].clone()
        not_done_actions = actions[new_valid_states_idx]
        if len(not_done_states) > 0:
            not_done_states = self.step(not_done_states, not_done_actions)
            new_states[new_valid_states_idx] = not_done_states

        exit_idx = valid_states_idx & actions.is_exit
        if exit_idx.any():
            exit_states = states[exit_idx].clone()
            for row_idx, state_tensor in enumerate(exit_states.tensor):
                non_padded_len = int((state_tensor != -1).sum().item())
                insert_pos = min(non_padded_len, MAX_EXPR_LENGTH - 1)
                state_tensor[insert_pos] = self.token_to_id_map[SEP_TOKEN]
                if insert_pos + 1 < MAX_EXPR_LENGTH:
                    state_tensor[insert_pos + 1 :] = -1
            exit_states._invalidate_masks_cache()
            new_states[exit_idx] = exit_states

        if states._conditions is not None:
            new_states._conditions = states._conditions
        return new_states

    def _backward_step(self, states: DiscreteStates, actions: Actions) -> DiscreteStates:
        new_states = states.clone()
        valid_states_idx: torch.Tensor = ~new_states.is_initial_state
        valid_actions = actions[valid_states_idx]
        valid_states = new_states[valid_states_idx]
        if len(valid_states) > 0:
            prev_states = self.backward_step(valid_states, valid_actions)
            new_states[valid_states_idx] = prev_states
        if states._conditions is not None:
            new_states._conditions = states._conditions
        return new_states

    def update_masks(self, states: DiscreteStates):
        batch_masks = []
        for state_tensor in states.tensor:
            if torch.all(state_tensor == self.sf):  # This is a sink state
                batch_masks.append([False] * self.n_actions)
                continue

            builder = ExpressionBuilder()
            token_ids = [tid.item() for tid in state_tensor if tid >= 0]
            for token_id in token_ids[1:]:
                builder.add_token(self.id_to_token_map[token_id])

            valid_actions = [False] * self.n_actions
            
            # Account for BEG_TOKEN at index 0
            beg_offset = len(self.beg_token)  # = 1
            n_ops = len(self.operators)
            n_features = len(self.features)
            n_dts = len(self.delta_times)

            for i, op_token in enumerate(self.operators):
                valid_actions[beg_offset + i] = builder.validate(op_token)
            for i, feature_token in enumerate(self.features):
                valid_actions[beg_offset + n_ops + i] = builder.validate(feature_token)
            for i, dt_token in enumerate(self.delta_times):
                valid_actions[beg_offset + n_ops + n_features + i] = builder.validate(dt_token)
            for i, const_token in enumerate(self.constants):
                valid_actions[beg_offset + n_ops + n_features + n_dts + i] = builder.validate(const_token)

            if len(token_ids) < MAX_EXPR_LENGTH:
                if builder.is_valid():
                    valid_actions[-1] = True
            else:
                valid_actions[-1] = True
            
            # Apply random mask dropout based on expression length
            # Longer expressions get higher dropout probability
            expr_length = len(token_ids)
            length_based_dropout_prob = self.mask_dropout_prob * (expr_length / MAX_EXPR_LENGTH)
            
            # set True actions to False (except the last action which is SEP)
            true_indices = [i for i in range(len(valid_actions) - 1) if valid_actions[i]]  # Exclude last action
            if valid_actions[-1] == True:
                if np.random.rand() < length_based_dropout_prob:
                    for idx in true_indices:
                        valid_actions[idx] = False
                    #print(f"[Mask Debug] Expr length: {expr_length}, Masked all {len(true_indices)} actions")
            

            
            batch_masks.append(valid_actions)
        
        states.forward_masks = torch.tensor(batch_masks, dtype=torch.bool, device=self._device)

    def reward(self, final_states: DiscreteStates) -> torch.Tensor:
        rewards = []
        for state_tensor in final_states.tensor:
            builder = ExpressionBuilder()
            token_ids = [tid.item() for tid in state_tensor if tid >= 0]
            
            # Reconstruct the expression for reward calculation
            for token_id in token_ids[1:]:
                builder.add_token(self.id_to_token_map[token_id])

            reward = 0.0
            if builder.is_valid():
                try:
                    expr = builder.get_tree()
                    
                    # Compute embedding only for this valid expression
                    embedding = None
                    if self.encoder is not None:
                        with torch.no_grad():
                            # Add batch dimension for single state
                            single_state = state_tensor.unsqueeze(0)
                            embedding = self.encoder(single_state).squeeze(0)
                    ic_reward, nov_reward, ssl_reward = self.pool.try_new_expr_with_ssl(expr, embedding)
                    reward = ic_reward + self.ssl_weight * ssl_reward + self.nov_weight * nov_reward
                except OutOfDataRangeError:
                    reward = 0.0
            rewards.append(np.maximum(reward, np.exp(-10)))
        
        return torch.tensor(rewards, dtype=torch.float, device=self._device)

