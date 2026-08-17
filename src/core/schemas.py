"""Pydantic data models for structured restaurant, review, recipe, and agent data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, field_validator


class Restaurant(BaseModel):
    """Normalized Schema for Restaurant Entity across all modules."""

    name: str = Field(..., description="Name of the restaurant")
    location: str = Field(default="", description="Neighborhood or city")
    type: str = Field(default="", description="Type/concept of dining establishment")
    food_style: str = Field(default="", description="Cuisine or food style")
    rating: Optional[float] = Field(default=None, description="Average rating out of 5.0")
    price_range: Optional[Union[int, str]] = Field(default=None, description="Price tier (1 to 4 or $ to $$$$)")
    signatures: List[str] = Field(default_factory=list, description="Signature dishes")
    vibe: Optional[Union[str, List[str]]] = Field(default="", description="Atmosphere or vibe tags")
    environment: str = Field(default="", description="Description of the physical ambience")
    shortcomings: List[str] = Field(default_factory=list, description="Potential shortcomings or cons")
    itemId: Optional[Union[int, str]] = Field(default=None, description="Unique identifier")

    @field_validator("price_range", mode="before")
    @classmethod
    def normalize_price(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, int):
            return v
        if isinstance(v, str):
            if v.isdigit():
                return int(v)
            if "$" in v:
                return len(v.strip())
        return None

    @property
    def vibe_list(self) -> List[str]:
        if isinstance(self.vibe, list):
            return self.vibe
        if isinstance(self.vibe, str) and self.vibe:
            return [v.strip() for v in self.vibe.split(",") if v.strip()]
        return []


class Review(BaseModel):
    """Schema for User Review."""

    reviewId: Optional[Union[int, str]] = None
    userId: Optional[str] = None
    itemId: Optional[Union[int, str]] = None
    restaurant_name: Optional[str] = None
    title: Optional[str] = None
    text: str = Field(..., description="Review text")
    date: Optional[str] = None
    rating: Optional[float] = None
    images: Optional[Union[str, List[str]]] = None
    image_captions: List[str] = Field(default_factory=list)


class Recipe(BaseModel):
    """Schema for Food Recipe with Multimodal Attributes."""

    id: Union[int, str]
    name: str
    cuisine: str
    servings: Optional[Union[int, str]] = None
    prep_time: Optional[str] = None
    cook_time: Optional[str] = None
    total_time: Optional[str] = None
    ingredients: List[str] = Field(default_factory=list)
    directions: List[str] = Field(default_factory=list)
    image_description: Optional[str] = None


class UserPreference(BaseModel):
    """Extracted user dining preferences."""

    favorite_cuisines: List[str] = Field(default_factory=list)
    dietary_restrictions: List[str] = Field(default_factory=list)
    preferred_vibes: List[str] = Field(default_factory=list)
    max_price_range: Optional[int] = None
    preferred_locations: List[str] = Field(default_factory=list)
    dining_goals: Optional[str] = None


class RecommendationResult(BaseModel):
    """Final Curated Recommendation Result."""

    restaurant_name: str
    location: str
    cuisine: str
    rating: float
    price_tier: str
    match_score: float
    executive_rationale: str
    recommended_dishes: List[str] = Field(default_factory=list)
    agent_critiques: Dict[str, str] = Field(default_factory=dict)
