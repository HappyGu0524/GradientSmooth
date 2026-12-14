class PromptIndexer:
    def __init__(self, tokenizer, start_tag="<|user_start|>", end_tag="<|user_end|>"):
        self.tokenizer = tokenizer
        self.start_tag = start_tag
        self.end_tag = end_tag
        self.start_tokens = tokenizer.encode(start_tag, add_special_tokens=False)
        self.end_tokens = tokenizer.encode(end_tag, add_special_tokens=False)
        assert len(self.start_tokens) == 1
        assert len(self.end_tokens) == 1
        self.start_tokens = self.start_tokens[0]
        self.end_tokens = self.end_tokens[0]
        print(self.start_tokens)
        print(self.end_tokens)

    def mark_prompt(self, prompt: str) -> str:
        return f"{self.start_tag}{prompt}{self.end_tag}"

    def find_token_range(self, input_ids: list[int]) -> tuple[int, int, list[int]]:
        print(input_ids)
        def find_sublist(main, sub):
            #print(main)
            for i in range(len(main)):
                if main[i] == sub:
                    return i
            return -1

        start_idx = find_sublist(input_ids, self.start_tokens)
        end_idx = find_sublist(input_ids, self.end_tokens)

        if start_idx == -1 or end_idx == -1:
            raise ValueError("target token not found")

        # extract the range of the content
        content_start_orig = start_idx + 1
        content_end_orig = end_idx

        # construct the new input_ids, removing the start and end tokens
        cleaned_ids = (
            input_ids[:start_idx] +
            input_ids[content_start_orig:content_end_orig] +
            input_ids[end_idx + 1:]
        )

        # in cleaned_ids, the content position starts at start_idx with length content_end_orig - content_start_orig
        new_content_start = start_idx
        new_content_end = start_idx + (content_end_orig - content_start_orig)

        return new_content_start, new_content_end, cleaned_ids