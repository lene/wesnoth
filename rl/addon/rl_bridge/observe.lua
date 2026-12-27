-- Builds what one side is allowed to see. Everything sent to the policy goes through here.
local M = {}
local DAMAGE_TYPES = { "blade", "pierce", "impact", "fire", "cold", "arcane" }

function M.shrouded(side, x, y) return wesnoth.sides.is_shrouded(side, { x, y }) end
-- wesnoth.sides.is_fogged is true for shrouded hexes too
function M.fogged(side, x, y) return wesnoth.sides.is_fogged(side, { x, y }) end

function M.visible_units(side)
	return wesnoth.units.find_on_map { wml.tag.filter_vision { side = side, visible = true } }
end

local function terrain_info(code)
	local i = wesnoth.terrain_types[code]
	return { name = i.id, village = i.village, castle = i.castle, keep = i.keep, healing = i.healing, light = i.light }
end

-- Terrain, labels and items. Shrouded hexes are sent as "" (unknown).
function M.map(side)
	local map, s = wesnoth.current.map, wesnoth.sides[side]
	local rows, types, items, labels = {}, {}, {}, {}
	for y = 1, map.playable_height do
		local row = {}
		for x = 1, map.playable_width do
			if s.shroud and M.shrouded(side, x, y) then
				row[x] = ""
			else
				local code = map[{ x, y }]
				row[x] = code
				if not types[code] then types[code] = terrain_info(code) end
				for _, item in ipairs(wesnoth.interface.get_items(x, y)) do
					local image = item.image or item.halo or ""
					if image ~= "" and (not item.team_name or item.team_name == "" or item.team_name == s.team_name)
						and (item.visible_in_fog ~= false or not M.fogged(side, x, y)) then
						items[#items + 1] = { x, y, image }
					end
				end
				local label = wesnoth.map.get_label({ x, y }) or wesnoth.map.get_label({ x, y }, side)
				if label and label.text then labels[#labels + 1] = { x, y, tostring(label.text) } end
			end
		end
		rows[y] = row
	end
	return { t = "map", w = map.playable_width, h = map.playable_height, terrain = rows, types = types,
		items = items, labels = labels }
end

local function attacks_of(u)
	local out = {}
	for i, a in ipairs(u.attacks) do
		local specials = {}
		for _, s in ipairs(a.specials) do specials[#specials + 1] = s[2].id or s[1] end
		out[i] = { name = a.name, type = a.type, range = a.range, damage = a.damage, strikes = a.number, specials = specials }
	end
	return out
end

-- What the abilities of a unit or unit type do, by their kind and not by their name: campaigns have their own names.
local function effects(cfg)
	local out = {}
	for _, ability in ipairs(wml.get_child(cfg, "abilities") or {}) do
		local kind, a = ability[1], ability[2]
		if kind == "heals" then
			out.heals = math.max(out.heals or 0, tonumber(a.value) or 0)
			if a.poison == "cured" then out.cures = 1 end
		elseif kind == "regenerate" then out.regenerates = math.max(out.regenerates or 0, tonumber(a.value) or 0)
		else out[kind] = 1 end
	end
	return out
end

local function is_loyal(u)
	if u.upkeep == "loyal" then return true end
	for _, id in ipairs(u.traits) do if id == "loyal" then return true end end
	return false
end

-- What the help and the unit sidebar show. `codes` are the terrain codes on the known map.
function M.unit_stats(u, codes)
	local move, defense, resist = {}, {}, {}
	for code in pairs(codes) do
		local cost = u:movement_on(code)
		if cost < 99 then move[code], defense[code] = cost, u:defense_on(code) end
	end
	for _, d in ipairs(DAMAGE_TYPES) do resist[d] = u:resistance_against(d) end
	return { type = u.type, level = u.level, cost = u.cost, alignment = u.alignment, race = u.race,
		max_moves = u.max_moves, abilities = u.abilities, traits = u.traits, advances_to = u.advances_to,
		effects = effects(u.__cfg), loyal = is_loyal(u),
		attacks = attacks_of(u), move_cost = move, defense = defense, resist = resist }
end

function M.recruit_stats(id)
	local ut = wesnoth.unit_types[id]
	return { cost = ut.cost, level = ut.level, max_hp = ut.max_hitpoints, max_moves = ut.max_moves,
		max_xp = ut.max_experience, alignment = ut.alignment, race = ut.race, abilities = ut.abilities,
		advances_to = ut.advances_to, attacks = attacks_of(ut), effects = effects(ut.__cfg) }
end

-- What the side can recruit: its own list, plus what single leaders can recruit in addition.
-- With several leaders, the game can refuse a type that another leader offers.
function M.recruits(side)
	local out, seen = {}, {}
	local function add(list)
		for _, id in ipairs(list) do
			if not seen[id] then
				seen[id] = true
				out[#out + 1] = id
			end
		end
	end
	add(wesnoth.sides[side].recruit)
	for _, u in ipairs(wesnoth.units.find_on_map { side = side, canrecruit = true }) do add(u.extra_recruit) end
	return out
end

local function statuses(u)
	local out = {}
	for _, s in ipairs { "poisoned", "slowed", "petrified", "uncovered", "unhealable" } do
		if u.status[s] then out[#out + 1] = s end
	end
	return out
end

-- Free castle hexes connected to a keep on which one of our leaders stands.
local function recruit_hexes(side, own, occupied, types, rows)
	local out, seen = {}, {}
	local function castle(x, y)
		local code = rows[y] and rows[y][x]
		return code and code ~= "" and types[code].castle
	end
	for _, u in ipairs(own) do
		local code = u.canrecruit and rows[u.y] and rows[u.y][u.x]
		if code and types[code] and types[code].keep then
			local todo = { { u.x, u.y } }
			seen[u.x * 1000 + u.y] = true
			while #todo > 0 do
				local h = table.remove(todo)
				for _, a in ipairs { wesnoth.map.get_adjacent_hexes(h[1], h[2]) } do
					local key = a[1] * 1000 + a[2]
					if not seen[key] and castle(a[1], a[2]) then
						seen[key] = true
						todo[#todo + 1] = { a[1], a[2] }
						if not occupied[key] then out[#out + 1] = { a[1], a[2] } end
					end
				end
			end
		end
	end
	return out
end

-- What the attack window shows before an attack: the weapon that is already selected, then for each weapon the chance to
-- kill, the chance to die, and the average damage dealt and taken. The selection follows battle_context::better_combat.
local function odds(u, enemy)
	local function round(v) return math.floor(v * 1000 + 0.5) / 1000 end
	local out, best = { 1 }, nil
	for i, attack in ipairs(u.attacks) do
		local us, them = wesnoth.simulate_combat(u, i, enemy)
		local kill, death = them.hp_chance[0], us.hp_chance[0]
		local function poison(c) return c.poisoned > 0 and (c.poisoned - c.hp_chance[0]) * wesnoth.game_config.poison_amount or 0 end
		local new = { kill - death / 2,
			(us.average_hp - poison(us)) / 2 - (them.average_hp - poison(them)), -them.average_hp }
		if attack.attack_weight > 0 then
			local better = not best
			if best then
				local a, b = new[1] - best[1], new[2] - best[2]
				if math.abs(a) > 0.01 then better = a > 0
				elseif math.abs(b) > 0.01 then better = b > 0
				else better = new[3] > best[3] end
			end
			if better then out[1], best = i, new end
		end
		out[i + 1] = { round(kill), round(death), round(enemy.hitpoints - them.average_hp), round(u.hitpoints - us.average_hp) }
	end
	return out
end

-- `without_actions` leaves out what the units can do now, for choices that have nothing to do with it.
function M.state(side, map, without_actions)
	local s, units, attacks, chances = wesnoth.sides[side], {}, {}, {}
	local vis = M.visible_units(side)
	local enemy_at, occupied, own = {}, {}, {}
	for _, u in ipairs(vis) do
		local key = u.x * 1000 + u.y
		occupied[key] = true
		if u.side == side then own[#own + 1] = u end
		if wesnoth.sides.is_enemy(side, u.side) and not u.status.petrified then enemy_at[key] = u end
	end
	-- The game shows the whole schedule, so players know when night falls. There is no time after the last turn.
	local turn, last = wesnoth.current.turn, wesnoth.scenario.turns
	local function bonus(hex, ahead)
		if last > 0 and turn + ahead > last then return nil end
		return wesnoth.schedule.get_time_of_day(hex, turn + ahead).lawful_bonus
	end
	for _, u in ipairs(vis) do
		local r = { id = u.id, name = u.name, type = u.type, side = u.side, enemy = wesnoth.sides.is_enemy(side, u.side),
			x = u.x, y = u.y, hp = u.hitpoints, max_hp = u.max_hitpoints, xp = u.experience, max_xp = u.max_experience,
			leader = u.canrecruit, status = statuses(u),
			light = wesnoth.schedule.get_illumination({ u.x, u.y }).lawful_bonus }
		-- the same terrain and lights, one turn later
		local now, soon = bonus({ u.x, u.y }, 0), bonus({ u.x, u.y }, 1)
		r.light_next = r.light + (soon or now) - now
		if u.side == side then
			r.moves, r.attacks = u.moves, u.attacks_left
			r.reach = {}
			if u.moves > 0 and not without_actions then
				-- the viewing side defaults to the unit's own side, so fog is respected
				for _, h in ipairs(wesnoth.paths.find_reach(u)) do
					if not occupied[h[1] * 1000 + h[2]] then r.reach[#r.reach + 1] = { h[1], h[2] } end
				end
			end
			if u.attacks_left > 0 and #u.attacks > 0 and not without_actions then
				for _, a in ipairs { wesnoth.map.get_adjacent_hexes(u.x, u.y) } do
					local e = enemy_at[a[1] * 1000 + a[2]]
					if e then
						attacks[#attacks + 1] = { u.x, u.y, e.x, e.y }
						chances[#attacks] = odds(u, e)
					end
				end
			end
		end
		units[#units + 1] = r
	end
	local recall = {}
	for _, u in ipairs(wesnoth.units.find_on_recall { side = side }) do
		recall[#recall + 1] = { id = u.id, name = u.name, type = u.type, level = u.level, hp = u.hitpoints,
			max_hp = u.max_hitpoints, xp = u.experience, max_xp = u.max_experience,
			max_moves = u.max_moves, attacks = attacks_of(u),
			effects = effects(u.__cfg), loyal = is_loyal(u),
			cost = u.recall_cost >= 0 and u.recall_cost or s.recall_cost }
	end
	-- The owner of a village is only shown where the side can see it now, or for its own villages.
	local villages = {}
	for _, v in ipairs(wesnoth.map.find { gives_income = true }) do
		local x, y = v[1], v[2]
		if not (s.shroud and M.shrouded(side, x, y)) then
			local owner = wesnoth.map.get_owner({ x, y }) or 0
			if owner ~= side and s.fog and M.fogged(side, x, y) then owner = -1 end
			villages[#villages + 1] = { x, y, owner }
		end
	end
	local fog
	if s.fog or s.shroud then
		fog = {}
		for y = 1, map.h do
			local row = {}
			for x = 1, map.w do row[x] = M.fogged(side, x, y) and "1" or "0" end
			fog[y] = table.concat(row)
		end
	end
	-- Parts of a map can have their own time of day (caves), so take it where our first unit stands.
	-- Do not pass wesnoth.current.schedule instead of a hex: that crashes Wesnoth 1.18.8.
	local at = own[1]
	local here = at and { at.x, at.y } or { 1, 1 }
	local tod = wesnoth.schedule.get_time_of_day(here)
	local coming = {}
	for ahead = 1, 5 do coming[ahead] = bonus(here, ahead) end
	return { t = "obs", side = side, turn = wesnoth.current.turn, max_turns = wesnoth.scenario.turns,
		gold = s.gold, income = s.net_income, recruits = M.recruits(side), objectives = s.objectives,
		tod = tod.id, lawful_bonus = tod.lawful_bonus, coming_bonus = coming, units = units, attacks = attacks, odds = chances, recall = recall,
		recruit_hexes = recruit_hexes(side, own, occupied, map.types, map.terrain),
		villages = villages, fog = fog }
end

-- Independent check for tests: how many of the units we sent are hidden from the side?
function M.count_leaks(side, obs)
	local sent, leaked, hidden = {}, 0, 0
	for _, u in ipairs(obs.units) do sent[u.id] = true end
	for _, u in ipairs(wesnoth.units.find_on_map {}) do
		local invisible = M.fogged(side, u.x, u.y) or M.shrouded(side, u.x, u.y)
		if not invisible and wesnoth.sides.is_enemy(side, u.side) and u:ability("hides") and not u.status.uncovered then
			invisible = true
			for _, a in ipairs { wesnoth.map.get_adjacent_hexes(u.x, u.y) } do
				local n = wesnoth.units.get(a[1], a[2])
				if n and wesnoth.sides.is_enemy(n.side, u.side) then invisible = false end
			end
		end
		if invisible then
			hidden = hidden + 1
			if sent[u.id] then leaked = leaked + 1 end
		end
	end
	return hidden, leaked
end

return M
