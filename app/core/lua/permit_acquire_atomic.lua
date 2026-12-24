-- 带租约的信号量获取（Python 侧替代 Redisson RPermitExpirableSemaphore）
-- 语义：先清理过期许可（score <= now），再判断数量是否 < maxPermits，允许则 ZADD 新许可
-- KEYS[1] = semaphoreKey（ZSET：member=permitId, score=过期时间戳 ms）
-- ARGV[1] = permitId
-- ARGV[2] = nowMs
-- ARGV[3] = leaseMs
-- ARGV[4] = maxPermits
-- 返回 1 表示获取成功；0 表示无可用许可
local semKey = KEYS[1]
local permitId = ARGV[1]
local nowMs = tonumber(ARGV[2])
local leaseMs = tonumber(ARGV[3])
local maxPermits = tonumber(ARGV[4])

-- 清理过期许可
redis.call('ZREMRANGEBYSCORE', semKey, '-inf', nowMs)
local current = redis.call('ZCARD', semKey)
if current >= maxPermits then
    return 0
end
redis.call('ZADD', semKey, nowMs + leaseMs, permitId)
return 1
