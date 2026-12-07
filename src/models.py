from pydantic import BaseModel, ConfigDict, Field, model_validator


class MinimalSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_range(self) -> "MinimalSource":
        if self.last_character_index <= self.first_character_index:
            raise ValueError("source range must be non-empty and half-open")
        return self


class Chunk(MinimalSource):
    text: str

    @model_validator(mode="after")
    def validate_chunk(self) -> "Chunk":
        expected_length = self.last_character_index - self.first_character_index
        if len(self.text) != expected_length:
            raise ValueError("chunk text length must match its source range")
        if len(self.text) > 2000:
            raise ValueError("chunk text cannot exceed 2000 characters")
        return self


class AnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[MinimalSource] = Field(default_factory=list)
