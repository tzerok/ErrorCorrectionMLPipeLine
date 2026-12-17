from pydantic import BaseModel, Field

class Review(BaseModel):
    product_id: str
    category: str
    review_text: str
    rating: float = Field(..., ge=0, le=5, description="Rating must be between 0 and 5")

review_features = ['product_id', 'category', 'review_text', 'rating']

review_schema = {
    'product_id': {
        'type': ['str'],
        'min_freq': 10
    },
    'category': {
        'type': ['str'],
        'min_freq': 10
    },
    'review_text': {
        'type': ['str']
    },
    'rating': {
        'type': ['number'],
        'range': [1, 5]
    }
}