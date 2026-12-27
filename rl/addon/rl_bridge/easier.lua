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

-- Calls change(unit) for every enemy, those here now and those that come later.
local function for_enemies(change)
	local function once(u)
		if not u or not wesnoth.sides.is_enemy(1, u.side) or u.variables.rl_easier then return end
		u.variables.rl_easier = true
		change(u)
	end
	for _, u in ipairs(wesnoth.units.find_on_map {}) do once(u) end
	wesnoth.game_events.add { name = "unit placed", first_time_only = false, action = function()
		local c = wesnoth.current.event_context
		once(wesnoth.units.get(c.x1, c.y1))
	end }
end

-- Enemies have fewer hitpoints, down to rule.hitpoints percent.
local function weaker(rule, ease)
	local share = 1 - (1 - rule.hitpoints / 100) * ease / 100
	for_enemies(function(u)
		local lost = u.max_hitpoints - math.max(1, math.floor(u.max_hitpoints * share + 0.5))
		if lost == 0 then return end
		u:add_modification("object", { { "effect", { apply_to = "hitpoints", increase_total = -lost, violate_maximum = false } } })
		u.hitpoints = math.min(u.hitpoints, u.max_hitpoints)
	end)
end

-- There are fewer enemies, down to rule.enemies percent. Leaders and units
-- with an id of their own stay, because the story may need them.
local function fewer(rule, ease)
	local share, seen = 1 - (1 - rule.enemies / 100) * ease / 100, 0
	for_enemies(function(u)
		if u.canrecruit or not u.id:match("%-%d+$") then return end
		seen = seen + 1
		if math.floor(seen * share + 1e-6) == math.floor((seen - 1) * share + 1e-6) then u:erase() end
	end)
end

-- First the way gets longer, with few enemies. Once the start is the real one, at 50, the other enemies come back.
local function closer_and_fewer(rule, ease)
	closer(rule, math.max(ease * 2 - 100, 0))
	fewer(rule, math.min(ease * 2, 100))
end

local function longer_and_fewer(rule, ease)
	longer(rule, ease)
	fewer(rule, ease)
end

-- A side that begins with less gold and has less income.
local function poorer(rule, ease)
	local side = wesnoth.sides[rule.side]
	local part = 1 - rule.less / 100 * ease / 100
	side.gold = math.floor(side.gold * part + 0.5)
	side.base_income = math.floor(side.base_income * part + 0.5)
end

-- More gold for the player, against the full enemy army.
local function richer(rule, ease)
	local side = wesnoth.sides[rule.side]
	side.gold = side.gold + math.floor(rule.more * ease / 100 + 0.5)
end

local kinds = { shorter = shorter, longer = longer, closer = closer, poorer = poorer, richer = richer, weaker = weaker, fewer = fewer,
	longer_and_fewer = longer_and_fewer,
	closer_and_fewer = closer_and_fewer }

function M.apply(rule, ease)
	kinds[rule.kind](rule, ease)
end

return M
