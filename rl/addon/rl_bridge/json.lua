-- Minimal JSON encoder. An empty table is encoded as [].
local ESC = { ['"'] = '\\"', ['\\'] = '\\\\', ['\n'] = '\\n', ['\r'] = '\\r', ['\t'] = '\\t' }

local function str(s)
	return '"' .. s:gsub('[%c"\\]', function(c) return ESC[c] or " " end) .. '"'
end

local function encode(v)
	local t = type(v)
	if t == "table" then
		local out = {}
		if #v > 0 or next(v) == nil then
			for i = 1, #v do out[i] = encode(v[i]) end
			return "[" .. table.concat(out, ",") .. "]"
		end
		for k, x in pairs(v) do out[#out + 1] = str(tostring(k)) .. ":" .. encode(x) end
		return "{" .. table.concat(out, ",") .. "}"
	elseif t == "number" or t == "boolean" then
		return tostring(v)
	elseif v == nil then
		return "null"
	end
	return str(tostring(v)) -- strings and translatable strings
end

return encode
