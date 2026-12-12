-- Kaptia Roblox Bridge: Studio plugin for Local AI Agent.
--
-- Polls the Local AI Agent bridge on 127.0.0.1 and executes only the
-- whitelisted commands below. There is no arbitrary Luau evaluation.
-- The token and port placeholders are replaced by roblox_install_plugin
-- when this file is copied into %LOCALAPPDATA%\Roblox\Plugins.

local HttpService = game:GetService("HttpService")
local ChangeHistoryService = game:GetService("ChangeHistoryService")

local TOKEN = "__KAPTIA_TOKEN__"
local PORT = "__KAPTIA_PORT__"
local BASE_URL = "http://127.0.0.1:" .. PORT
local HEADERS = { ["X-Kaptia-Token"] = TOKEN }

local ALLOWED_CLASSES = {
	Part = true, WedgePart = true, CornerWedgePart = true, Model = true,
	Folder = true, Script = true, LocalScript = true, ModuleScript = true,
	SpawnLocation = true, Seat = true, VehicleSeat = true, Tool = true,
	PointLight = true, SpotLight = true, SurfaceLight = true, Sound = true,
	StringValue = true, IntValue = true, NumberValue = true, BoolValue = true,
	Vector3Value = true, Color3Value = true, ObjectValue = true,
	ScreenGui = true, Frame = true, TextLabel = true, TextButton = true,
	ImageLabel = true, ImageButton = true, UICorner = true, UIListLayout = true,
	ParticleEmitter = true, Attachment = true, WeldConstraint = true,
	HingeConstraint = true, ProximityPrompt = true, ClickDetector = true,
	Decal = true, Texture = true, Sky = true, Atmosphere = true,
}

local ALLOWED_PROPERTIES = {
	Name = true, Position = true, Size = true, Color = true,
	BrickColor = true, Material = true, Anchored = true, CanCollide = true,
	CanQuery = true, CanTouch = true, Transparency = true, Reflectance = true,
	Shape = true, TopSurface = true, BottomSurface = true, CastShadow = true,
	Locked = true, Text = true, TextColor3 = true, TextSize = true, Font = true,
	BackgroundColor3 = true, BackgroundTransparency = true, BorderSizePixel = true,
	Value = true, Enabled = true, Brightness = true, Range = true, Angle = true,
	Volume = true, SoundId = true, Looped = true, Image = true, Texture = true,
	Visible = true, ZIndex = true, CornerRadius = true, ActionText = true,
	ObjectText = true, MaxActivationDistance = true, HoldDuration = true,
}

local function convertValue(value)
	if typeof(value) ~= "table" then
		return value
	end
	local kind = value.type
	local raw = value.value
	if kind == "Vector3" then
		return Vector3.new(raw[1], raw[2], raw[3])
	elseif kind == "Color3" then
		return Color3.new(raw[1], raw[2], raw[3])
	elseif kind == "UDim2" then
		return UDim2.new(raw[1], raw[2], raw[3], raw[4])
	elseif kind == "UDim" then
		return UDim.new(raw[1], raw[2])
	elseif kind == "BrickColor" then
		return BrickColor.new(raw)
	elseif kind == "Enum" then
		local enumType, item = string.match(raw, "^([%w]+)%.([%w]+)$")
		if enumType and Enum[enumType] and Enum[enumType][item] then
			return Enum[enumType][item]
		end
		error("unknown Enum value: " .. tostring(raw))
	end
	error("unknown typed value: " .. tostring(kind))
end

local function resolvePath(path)
	local segments = string.split(path, "/")
	local current
	local ok, service = pcall(function()
		return game:GetService(segments[1])
	end)
	if ok and service then
		current = service
	else
		current = game:FindFirstChild(segments[1])
	end
	if not current then
		error("path not found: " .. path)
	end
	for i = 2, #segments do
		current = current:FindFirstChild(segments[i])
		if not current then
			error("path not found: " .. path)
		end
	end
	return current
end

local function fullPath(instance)
	local parts = {}
	local current = instance
	while current and current ~= game do
		table.insert(parts, 1, current.Name)
		current = current.Parent
	end
	return table.concat(parts, "/")
end

local function applyProperties(instance, properties)
	local errors = {}
	for name, value in pairs(properties or {}) do
		if not ALLOWED_PROPERTIES[name] then
			table.insert(errors, name .. ": property not allowed")
		else
			local ok, err = pcall(function()
				instance[name] = convertValue(value)
			end)
			if not ok then
				table.insert(errors, name .. ": " .. tostring(err))
			end
		end
	end
	return errors
end

local handlers = {}

function handlers.create_instance(args)
	if not ALLOWED_CLASSES[args.class_name] then
		error("class not allowed: " .. tostring(args.class_name))
	end
	local parent = resolvePath(args.parent_path)
	local instance = Instance.new(args.class_name)
	instance.Name = args.name
	local errors = applyProperties(instance, args.properties)
	if args.source ~= nil then
		if not instance:IsA("LuaSourceContainer") then
			instance:Destroy()
			error("source can only be set on Script/LocalScript/ModuleScript")
		end
		instance.Source = args.source
	end
	instance.Parent = parent
	return { path = fullPath(instance), class_name = instance.ClassName, property_errors = errors }
end

function handlers.set_properties(args)
	local instance = resolvePath(args.path)
	local errors = applyProperties(instance, args.properties)
	return { path = fullPath(instance), property_errors = errors }
end

function handlers.set_script_source(args)
	local instance = resolvePath(args.path)
	if not instance:IsA("LuaSourceContainer") then
		error("not a script: " .. args.path)
	end
	instance.Source = args.source
	return { path = fullPath(instance), source_bytes = #args.source }
end

function handlers.delete_instance(args)
	local segments = string.split(args.path, "/")
	if #segments < 2 then
		error("refusing to delete a service: " .. args.path)
	end
	local instance = resolvePath(args.path)
	local path = fullPath(instance)
	instance:Destroy()
	return { deleted = path }
end

function handlers.list_children(args)
	local root = resolvePath(args.path)
	local items = {}
	local function walk(instance, depth)
		for _, child in ipairs(instance:GetChildren()) do
			if #items >= 500 then
				return
			end
			table.insert(items, {
				name = child.Name,
				class_name = child.ClassName,
				path = fullPath(child),
			})
			if args.recursive and depth < 6 then
				walk(child, depth + 1)
			end
		end
	end
	walk(root, 1)
	return { path = fullPath(root), count = #items, children = items }
end

local toolbar = plugin:CreateToolbar("Kaptia")
local button = toolbar:CreateButton(
	"Kaptia Bridge", "Toggle the Local AI Agent bridge connection", "")
button.ClickableWhenViewportHidden = true

local enabled = false

local function report(id, ok, result, errorMessage)
	local payload = HttpService:JSONEncode({
		id = id, ok = ok, result = result, error = errorMessage,
	})
	pcall(function()
		HttpService:PostAsync(BASE_URL .. "/result", payload,
			Enum.HttpContentType.ApplicationJson, false, HEADERS)
	end)
end

local function pollLoop()
	while enabled do
		local ok, response = pcall(function()
			return HttpService:GetAsync(BASE_URL .. "/poll", true, HEADERS)
		end)
		if ok then
			local decoded = HttpService:JSONDecode(response)
			local command = decoded and decoded.command
			if command and command.id and handlers[command.type] then
				local success, result = pcall(handlers[command.type], command.arguments or {})
				if success then
					ChangeHistoryService:SetWaypoint("Kaptia: " .. command.type)
					report(command.id, true, result, nil)
				else
					report(command.id, false, nil, tostring(result))
				end
			elseif command and command.id then
				report(command.id, false, nil, "command not allowed: " .. tostring(command.type))
			end
		end
		task.wait(0.5)
	end
end

button.Click:Connect(function()
	if TOKEN == "__KAPTIA_TOKEN__" then
		warn("[Kaptia] Plugin not configured: run roblox_install_plugin from Local AI Agent first.")
		return
	end
	enabled = not enabled
	button:SetActive(enabled)
	print("[Kaptia] Bridge " .. (enabled and "connected to " .. BASE_URL or "disconnected"))
	if enabled then
		task.spawn(pollLoop)
	end
end)
