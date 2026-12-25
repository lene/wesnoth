-- Starts a scenario closer to its goal, so that a side that never wins can learn what winning looks like.
-- `ease` goes from 0 (the real start) to 100. goals/easier.json says what each scenario needs.
local M = {}

-- Fewer turns to survive: the scenario begins later, but not after rule.latest_turn, because its story needs the events
-- after that. If that is not enough, it also ends sooner.
local function shorter(rule, ease)
	local last = wesnoth.scenario.turns
	local length = last - math.floor((last - rule.fewest_turns) * ease / 100 + 0.5)
	local first = math.min(last - length + 1, rule.latest_turn)
	if first > 1 then wesnoth.wml_actions.modify_turns { current = first } end
	if first + length - 1 < last then wesnoth.wml_actions.modify_turns { value = first + length - 1 } end
end

-- More turns than the scenario allows.
local function longer(rule, ease)
	wesnoth.wml_actions.modify_turns { add = math.floor(rule.extra_turns * ease / 100 + 0.5) }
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

-- A side that begins with less gold and has less income.
local function poorer(rule, ease)
	local side = wesnoth.sides[rule.side]
	local part = 1 - rule.less / 100 * ease / 100
	side.gold = math.floor(side.gold * part + 0.5)
	side.base_income = math.floor(side.base_income * part + 0.5)
end

function M.apply(rule, ease)
	local kinds = { shorter = shorter, longer = longer, closer = closer, poorer = poorer }
	kinds[rule.kind](rule, ease)
end

return M
