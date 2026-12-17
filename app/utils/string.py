import math
import re
import hashlib
import numpy as np
import chardet
import unicodedata
from langdetect import detect

class String:
    @staticmethod
    def split_words(sentence):
        return re.findall(r'\w+', sentence)
    
    @staticmethod
    def scale_to_5(value):
        """
        Rating on a 1-5 scale, or None when it cannot be read.
        - 'x/y' (RateBeer, e.g. '13/20') is a fraction: 1 + round(x/y * 4)
        - a plain number (BeerAdvocate '4.5', Amazon 4.0) is already on a 0-5 scale: rounded
        Halves round up (2.5 -> 3); results are kept within 1-5.
        """
        try:
            text = str(value).strip()
            if '/' in text:
                numerator, denominator = text.split('/')
                scaled = 1 + math.floor(float(numerator) / float(denominator) * 4 + 0.5)
            else:
                scaled = math.floor(float(text) + 0.5)
        except (ValueError, ZeroDivisionError, OverflowError):  # also NaN and infinity
            return None
        return min(max(int(scaled), 1), 5)
    
    @staticmethod
    def truncate_text(text, tokenizer):
        max_length = tokenizer.model_max_length
        tokens = tokenizer.encode(text, truncation=True, max_length=max_length, return_tensors="pt")
        return tokenizer.decode(tokens[0], skip_special_tokens=True)

    @staticmethod
    def encode_to_identifier(input_string, length=10):  # increase the length if there are too many unique strings
        if input_string is np.nan:
            return np.nan
        hash_object = hashlib.sha256(input_string.encode('utf-8'))
        hex_dig = hash_object.hexdigest()
        return hex_dig[:length]
    
    @staticmethod
    def normalize_text_encoding(text):
        if not isinstance(text, str):
            return text

        # Try chardet first
        try:
            detected = chardet.detect(text.encode())
            if detected['encoding'] and detected['confidence'] > 0.8:
                # Convert to UTF-8 through detected encoding
                text = text.encode(detected['encoding']).decode('utf-8')
                return text
        except:
            pass

        # Fallback to common encoding corrections if chardet fails
        corrections = [
            # Fix double-encoded UTF-8
            lambda t: t.encode('latin1').decode('utf-8') if '\\x' in t else t,
            
            # Fix mojibake
            lambda t: t.encode('cp1252', errors='ignore').decode('utf-8', errors='ignore'),
            
            # Fix ASCII encoding
            lambda t: t.encode('ascii', errors='ignore').decode('utf-8', errors='ignore'),
            
            # Normalize unicode
            lambda t: unicodedata.normalize('NFKC', t)
        ]
        
        for fix in corrections:
            try:
                text = fix(text)
            except Exception:
                continue

        # Validate final UTF-8
        try:
            text.encode('utf-8').decode('utf-8')
        except:
            text = text.encode('utf-8', errors='ignore').decode('utf-8')
    
        return text
    
    @staticmethod
    def is_english(text_to_check):
        try:
            if detect(text_to_check) == 'en':
                return True
            else:
                return False
        except Exception:
            raise Exception("something else happened while tryiong to detect text language")