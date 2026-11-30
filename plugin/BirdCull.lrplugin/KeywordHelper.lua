-- Hierarchical Chinese keyword helper for Lightroom Classic (must run inside catalog:withWriteAccessDo)

local LrTasks = import 'LrTasks'
local KeywordHelper = {}

local function split_path(path)
    local parts = {}
    for part in string.gmatch(path, '([^>]+)') do
        local trimmed = string.match(part, '^%s*(.-)%s*$')
        if trimmed and trimmed ~= '' then
            table.insert(parts, trimmed)
        end
    end
    return parts
end

function KeywordHelper.getOrCreateHierarchy(catalog, keywordPath, cache)
    if not keywordPath or keywordPath == '' then
        return nil
    end
    if cache and cache[keywordPath] then
        return cache[keywordPath]
    end

    local parts = split_path(keywordPath)
    if #parts == 0 then
        return nil
    end

    local parent = nil
    local acc = ''
    for i, name in ipairs(parts) do
        acc = (i == 1) and name or (acc .. '>' .. name)
        if cache and cache[acc] then
            parent = cache[acc]
        else
            local ok, kw = LrTasks.pcall(function()
                -- returnExisting = true ensures idempotent creation under parent
                return catalog:createKeyword(name, {}, true, parent, true)
            end)
            if not ok or not kw then
                return nil
            end
            if cache then
                cache[acc] = kw
            end
            parent = kw
        end
    end

    return parent
end

function KeywordHelper.applyKeywords(catalog, photo, keywordPaths, cache)
    if not keywordPaths or type(keywordPaths) ~= 'table' then
        return
    end
    for _, path in ipairs(keywordPaths) do
        local kw = KeywordHelper.getOrCreateHierarchy(catalog, path, cache)
        if kw then
            LrTasks.pcall(function()
                photo:addKeyword(kw)
            end)
        end
    end
end

return KeywordHelper
