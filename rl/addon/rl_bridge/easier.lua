-- Starts a scenario closer to its goal, so that a side that never wins can learn what winning looks like.
-- `ease` goes from 0 (the real start) to 100. goals/easier.json says what each scenario needs.
local M = {}

-- The scenario begins some turns later.
local function later(rule, ease)
	local turn = 1 + math.floor((rule.latest_turn - 1) * ease / 100 + 0.5)
	if turn > 1 then wesnoth.wml_actions.modify_turns { current = turn } end
end

-- One unit begins further along its way to a hex, and the rest of its side goes with it.
local function closer(rule, ease)
	local unit = wesnoth.units.find_on_map { id = rule.unit }[1]
	local path = wesnoth.paths.find_path(unit, rule.x, rule.y, { ignore_units = true, ignore_visibility = true, max_cost = 999 })
	-- the last hexes would win at once
	local step = 1 + math.floor((#path - 1 - rule.keep_away) * ease / 100 + 0.5)
	if step <= 1 then return end
	local x, y = path[step][1], path[step][2]
	local group = wesnoth.units.find_on_map { side = unit.side }
	local function place(u)
		local vx, vy = wesnoth.paths.find_vacant_hex(x, y, u)
		u.loc = { vx, vy }
	end
	place(unit)
	for _, u in ipairs(group) do
		if u.id ~= unit.id then
			place(u)
			if u.x == rule.x and u.y == rule.y then place(u) end -- do not block the goal: move on to the next free hex
		end
	end
end

function M.apply(rule, ease)
	if rule.kind == "later" then later(rule, ease) else closer(rule, ease) end
end

return M
