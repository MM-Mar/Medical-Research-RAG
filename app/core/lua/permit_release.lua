-- 释放许可（ZREM）
-- KEYS[1] = semaphoreKey
-- ARGV[1] = permitId
redis.call('ZREM', KEYS[1], ARGV[1])
return 1
