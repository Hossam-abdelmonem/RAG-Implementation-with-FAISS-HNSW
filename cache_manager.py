"""
Caching system for latency reduction
"""
import hashlib
import json
import pickle
from pathlib import Path
from typing import Optional, Any
import time
import redis
from functools import wraps

class CacheManager:
    """Manages caching for queries and embeddings"""
    
    def __init__(
        self,
        enable_cache: bool = True,
        cache_dir: Optional[Path] = None,
        use_redis: bool = False,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0,
        ttl: int = 3600
    ):
        self.enable_cache = enable_cache
        self.cache_dir = cache_dir or Path("./cache")
        self.cache_dir.mkdir(exist_ok=True)
        self.use_redis = use_redis
        self.ttl = ttl
        
        # Initialize Redis if enabled
        self.redis_client = None
        if use_redis and enable_cache:
            try:
                self.redis_client = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    db=redis_db,
                    decode_responses=False
                )
                # Test connection
                self.redis_client.ping()
                print(f"Connected to Redis at {redis_host}:{redis_port}")
            except Exception as e:
                print(f"Failed to connect to Redis: {e}. Falling back to file cache.")
                self.use_redis = False
    
    def _get_key(self, query: str, prefix: str = "query") -> str:
        """Generate cache key from query"""
        key_string = f"{prefix}:{query}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get(self, query: str, prefix: str = "query") -> Optional[Any]:
        """Get cached result"""
        if not self.enable_cache:
            return None
        
        key = self._get_key(query, prefix)
        
        # Try Redis first
        if self.use_redis and self.redis_client:
            try:
                cached = self.redis_client.get(key)
                if cached:
                    return pickle.loads(cached)
            except Exception as e:
                print(f"Redis get error: {e}")
        
        # Fallback to file cache
        cache_file = self.cache_dir / f"{key}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    data = pickle.load(f)
                    # Check TTL
                    if time.time() - data.get('timestamp', 0) < self.ttl:
                        return data.get('value')
                    else:
                        # Expired, delete file
                        cache_file.unlink()
            except Exception as e:
                print(f"Error reading cache file: {e}")
        
        return None
    
    def set(self, query: str, value: Any, prefix: str = "query"):
        """Set cache value"""
        if not self.enable_cache:
            return
        
        key = self._get_key(query, prefix)
        cache_data = {
            'value': value,
            'timestamp': time.time()
        }
        
        # Try Redis first
        if self.use_redis and self.redis_client:
            try:
                serialized = pickle.dumps(cache_data)
                self.redis_client.setex(key, self.ttl, serialized)
                return
            except Exception as e:
                print(f"Redis set error: {e}")
        
        # Fallback to file cache
        cache_file = self.cache_dir / f"{key}.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
        except Exception as e:
            print(f"Error writing cache file: {e}")
    
    def clear(self, prefix: Optional[str] = None):
        """Clear cache"""
        if self.use_redis and self.redis_client:
            try:
                if prefix:
                    pattern = f"*{self._get_key('', prefix)}*"
                    keys = self.redis_client.keys(pattern)
                    if keys:
                        self.redis_client.delete(*keys)
                else:
                    self.redis_client.flushdb()
            except Exception as e:
                print(f"Error clearing Redis cache: {e}")
        
        # Clear file cache
        if prefix:
            pattern = f"{prefix}_*.pkl"
            for cache_file in self.cache_dir.glob(pattern):
                cache_file.unlink()
        else:
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()
    
    def cache_query(self, prefix: str = "query"):
        """Decorator for caching query results"""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                # Use first argument as query if it's a string
                query = args[0] if args and isinstance(args[0], str) else str(args)
                
                # Check cache
                cached = self.get(query, prefix)
                if cached is not None:
                    return cached
                
                # Execute function
                result = func(*args, **kwargs)
                
                # Cache result
                self.set(query, result, prefix)
                
                return result
            return wrapper
        return decorator

