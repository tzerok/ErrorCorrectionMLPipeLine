from utils.string import String

class Object:
    @staticmethod
    def create_amazon_review(df):
        try:
            reviews = df[['asin', 'parent_asin', 'rating', 'text']].copy()
            reviews.rename(columns={"asin": "product_id", "parent_asin": "category", "text": "review_text"}, inplace=True)
            return reviews
        except Exception as e:
            print('Error create Amazon review', e)

    @staticmethod
    def create_beer_review(df):
        try:
            reviews = df[['beer/name', 'beer/style', 'review/text', 'review/overall']].copy()
            reviews.rename(columns={"beer/name": "product_id", "beer/style": "category", "review/text": "review_text", "review/overall": "rating"}, inplace=True)
            
            reviews['rating'] = reviews['rating'].apply(String.scale_to_5)
            return reviews
        except Exception as e:
            print('Error create Beer review', e)