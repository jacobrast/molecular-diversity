"""Episode-local token prefix blocking for evaluation-only novelty decoding."""


class SeenMoleculePrefixBlock:
    """Block the last token of each previously emitted valid token sequence.

    This blocks an exact spelling and any continuation from that same token
    prefix. Alternate encodings remain possible and are still scored by the
    canonical molecule evaluator. Invalid generations do not add a block.
    """

    penalty = None
    eligibility_key = "valid"

    @staticmethod
    def repeat_target(tokens, eos_token_ids):
        return tuple(tokens[:-1]), (tokens[-1],)

    def __init__(self, episodes, prompt_width, eos_token_ids):
        self.prompt_width = prompt_width
        self.targets_by_batch = []
        for rows in episodes:
            targets = {}
            for row in rows:
                if not row[self.eligibility_key]:
                    continue
                tokens = row["response_token_ids"]
                if tokens and tokens[-1] in eos_token_ids:
                    tokens = tokens[:-1]
                if tokens:
                    prefix, token_ids = self.repeat_target(tokens, eos_token_ids)
                    targets.setdefault(prefix, set()).update(token_ids)
            self.targets_by_batch.append(targets)
        self.active_lengths = {
            len(prefix) for targets in self.targets_by_batch for prefix in targets
        }

    def __call__(self, input_ids, scores):
        length = input_ids.shape[1] - self.prompt_width
        if length not in self.active_lengths:
            return scores
        suffixes = input_ids[:, self.prompt_width:].tolist()
        batch_indices = []
        token_indices = []
        for index, suffix in enumerate(suffixes):
            blocked_tokens = self.targets_by_batch[index].get(tuple(suffix), ())
            batch_indices.extend([index] * len(blocked_tokens))
            token_indices.extend(blocked_tokens)
        if token_indices:
            if self.penalty is None:
                scores[batch_indices, token_indices] = float("-inf")
            else:
                scores[batch_indices, token_indices] -= self.penalty
        return scores


class SeenMoleculePrefixPenalty(SeenMoleculePrefixBlock):
    """Reduce the odds of repeating a previous spelling by exp(-3)."""

    penalty = 3.0


class SeenThinkingAnswerPrefixBlock(SeenMoleculePrefixBlock):
    """Apply episode-local blocks to the answer after each row's reasoning ends."""

    def __init__(self, episodes, prompt_width, eos_token_ids, thinking_start, thinking_end):
        from molrl.generation import strict_reasoning_answer

        answers_by_episode = []
        for rows in episodes:
            answers = []
            for row in rows:
                if row[self.eligibility_key]:
                    answer, _, _ = strict_reasoning_answer(row["response_token_ids"], thinking_start, thinking_end)
                    if answer:
                        answers.append({**row, "response_token_ids": answer})
            answers_by_episode.append(answers)
        super().__init__(answers_by_episode, prompt_width, eos_token_ids)
        self.thinking_end = thinking_end
        self.waiting = {i for i, targets in enumerate(self.targets_by_batch) if targets}
        self.answer_starts = {}
        self.observed_width = prompt_width

    def __call__(self, input_ids, scores):
        width = input_ids.shape[1]
        if self.waiting and width > self.observed_width:
            new_tokens = input_ids[:, self.observed_width:width].tolist()
            closed = {}
            for row in self.waiting:
                if self.thinking_end in new_tokens[row]:
                    closed[row] = self.observed_width + new_tokens[row].index(self.thinking_end) + 1
            self.answer_starts.update(closed)
            self.waiting.difference_update(closed)
        self.observed_width = width
        for row, start in self.answer_starts.items():
            if width - start in self.active_lengths:
                suffix = tuple(input_ids[row, start:].tolist())
                blocked = self.targets_by_batch[row].get(suffix)
                if blocked:
                    scores[row, sorted(blocked)] = float("-inf")
        return scores


class SeenQualifyingPrefixBlock(SeenMoleculePrefixBlock):
    """Block repeated spellings only after they pass the task constraints."""

    eligibility_key = "constraints_satisfied"


class SeenMoleculeEndBlock(SeenMoleculePrefixBlock):
    """Block termination at an exact prior spelling and allow extensions."""

    @staticmethod
    def repeat_target(tokens, eos_token_ids):
        return tuple(tokens), eos_token_ids
