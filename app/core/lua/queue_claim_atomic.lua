-- 队头窗口 claim（对齐 Java queue_claim_atomic.lua）
-- KEYS[1] = queueKey
-- ARGV[1] = requestId
-- ARGV[2] = maxRank（当前可用许可数）
-- ARGV[3] = entryKeyPrefix
-- 返回 {1, score} 表示 claim 成功；{0} 表示不在存活队头窗口内
local queueKey = KEYS[1]
local requestId = ARGV[1]
local maxRank = tonumber(ARGV[2])
local entryPrefix = ARGV[3]
local slack = 16

local headEntries = redis.call('ZRANGE', queueKey, 0, maxRank + slack - 1)
local liveRank = -1
local liveCount = 0
for i = 1, #headEntries do
    local member = headEntries[i]
    if redis.call('EXISTS', entryPrefix .. member) == 1 then
        if member == requestId then
            liveRank = liveCount
        end
        liveCount = liveCount + 1
    else
        -- 僵尸条目：存活标记过期，顺手清掉
        redis.call('ZREM', queueKey, member)
    end
end

if liveRank < 0 or liveRank >= maxRank then
    return {0}
end

local score = redis.call('ZSCORE', queueKey, requestId)
redis.call('ZREM', queueKey, requestId)
redis.call('DEL', entryPrefix .. requestId)
return {1, score}
