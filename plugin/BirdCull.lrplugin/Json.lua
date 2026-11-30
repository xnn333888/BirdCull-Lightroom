-- Pure Lua 5.1 JSON encoder/decoder for Adobe Lightroom Classic SDK

local Json = {}

local escape_char_map = {
    ['\\'] = '\\\\',
    ['"']  = '\\"',
    ['\b'] = '\\b',
    ['\f'] = '\\f',
    ['\n'] = '\\n',
    ['\r'] = '\\r',
    ['\t'] = '\\t',
}

local function escape_str(s)
    return s:gsub('[\\"\b\f\n\r\t]', escape_char_map)
end

local function is_array(t)
    local max_idx = 0
    local count = 0
    for k, _ in pairs(t) do
        if type(k) ~= 'number' or k <= 0 or math.floor(k) ~= k then
            return false
        end
        if k > max_idx then max_idx = k end
        count = count + 1
    end
    return max_idx == count
end

function Json.encode(val)
    local tv = type(val)
    if val == nil then
        return 'null'
    elseif tv == 'boolean' then
        return val and 'true' or 'false'
    elseif tv == 'number' then
        if val ~= val or val == math.huge or val == -math.huge then
            return 'null'
        end
        return tostring(val)
    elseif tv == 'string' then
        return '"' .. escape_str(val) .. '"'
    elseif tv == 'table' then
        local out = {}
        if is_array(val) then
            for i = 1, #val do
                out[i] = Json.encode(val[i])
            end
            return '[' .. table.concat(out, ',') .. ']'
        else
            for k, v in pairs(val) do
                table.insert(out, '"' .. escape_str(tostring(k)) .. '":' .. Json.encode(v))
            end
            return '{' .. table.concat(out, ',') .. '}'
        end
    end
    return 'null'
end

local function codepoint_to_utf8(n)
    if n <= 0x7f then
        return string.char(n)
    elseif n <= 0x7ff then
        return string.char(0xc0 + math.floor(n / 0x40), 0x80 + (n % 0x40))
    elseif n <= 0xffff then
        return string.char(
            0xe0 + math.floor(n / 0x1000),
            0x80 + (math.floor(n / 0x40) % 0x40),
            0x80 + (n % 0x40)
        )
    elseif n <= 0x10ffff then
        return string.char(
            0xf0 + math.floor(n / 0x40000),
            0x80 + (math.floor(n / 0x1000) % 0x40),
            0x80 + (math.floor(n / 0x40) % 0x40),
            0x80 + (n % 0x40)
        )
    end
    return '?'
end

function Json.decode(str)
    if type(str) ~= 'string' or str == '' then
        return nil, 'empty json'
    end
    local pos = 1
    local len = #str

    local function skip_ws()
        while pos <= len do
            local c = str:sub(pos, pos)
            if c == ' ' or c == '\t' or c == '\r' or c == '\n' then
                pos = pos + 1
            else
                break
            end
        end
    end

    local parse_value

    local function parse_string()
        pos = pos + 1 -- skip opening "
        local out = {}
        while pos <= len do
            local c = str:sub(pos, pos)
            if c == '"' then
                pos = pos + 1
                return table.concat(out)
            elseif c == '\\' then
                pos = pos + 1
                local esc = str:sub(pos, pos)
                if esc == '"' or esc == '\\' or esc == '/' then
                    table.insert(out, esc)
                elseif esc == 'b' then table.insert(out, '\b')
                elseif esc == 'f' then table.insert(out, '\f')
                elseif esc == 'n' then table.insert(out, '\n')
                elseif esc == 'r' then table.insert(out, '\r')
                elseif esc == 't' then table.insert(out, '\t')
                elseif esc == 'u' then
                    local hex = str:sub(pos + 1, pos + 4)
                    local n = tonumber(hex, 16) or 63
                    pos = pos + 4
                    -- Handle UTF-16 surrogate pair
                    if n >= 0xd800 and n <= 0xdbff and str:sub(pos + 1, pos + 2) == '\\u' then
                        local hex2 = str:sub(pos + 3, pos + 6)
                        local n2 = tonumber(hex2, 16)
                        if n2 and n2 >= 0xdc00 and n2 <= 0xdfff then
                            n = 0x10000 + (n - 0xd800) * 0x400 + (n2 - 0xdc00)
                            pos = pos + 6
                        end
                    end
                    table.insert(out, codepoint_to_utf8(n))
                else
                    table.insert(out, esc)
                end
                pos = pos + 1
            else
                table.insert(out, c)
                pos = pos + 1
            end
        end
        error('unterminated string')
    end

    local function parse_number()
        local s, e = str:find('^-?%d+%.?%d*[eE]?[+-]?%d*', pos)
        if not s then error('invalid number at ' .. pos) end
        pos = e + 1
        return tonumber(str:sub(s, e))
    end

    local function parse_array()
        pos = pos + 1
        local arr = {}
        skip_ws()
        if str:sub(pos, pos) == ']' then
            pos = pos + 1
            return arr
        end
        while pos <= len do
            skip_ws()
            table.insert(arr, parse_value())
            skip_ws()
            local c = str:sub(pos, pos)
            if c == ']' then
                pos = pos + 1
                return arr
            elseif c == ',' then
                pos = pos + 1
            else
                error('expected , or ] at ' .. pos)
            end
        end
        error('unterminated array')
    end

    local function parse_object()
        pos = pos + 1
        local obj = {}
        skip_ws()
        if str:sub(pos, pos) == '}' then
            pos = pos + 1
            return obj
        end
        while pos <= len do
            skip_ws()
            if str:sub(pos, pos) ~= '"' then
                error('expected object key at ' .. pos)
            end
            local k = parse_string()
            skip_ws()
            if str:sub(pos, pos) ~= ':' then
                error('expected : at ' .. pos)
            end
            pos = pos + 1
            skip_ws()
            obj[k] = parse_value()
            skip_ws()
            local c = str:sub(pos, pos)
            if c == '}' then
                pos = pos + 1
                return obj
            elseif c == ',' then
                pos = pos + 1
            else
                error('expected , or } at ' .. pos)
            end
        end
        error('unterminated object')
    end

    parse_value = function()
        skip_ws()
        local c = str:sub(pos, pos)
        if c == '"' then return parse_string()
        elseif c == '{' then return parse_object()
        elseif c == '[' then return parse_array()
        elseif c == '-' or (c >= '0' and c <= '9') then return parse_number()
        elseif str:sub(pos, pos + 3) == 'true' then pos = pos + 4; return true
        elseif str:sub(pos, pos + 4) == 'false' then pos = pos + 5; return false
        elseif str:sub(pos, pos + 3) == 'null' then pos = pos + 4; return nil
        else
            error('unexpected character "' .. c .. '" at ' .. pos)
        end
    end

    local ok, res = pcall(parse_value)
    if not ok then
        return nil, res
    end
    return res, nil
end

return Json
