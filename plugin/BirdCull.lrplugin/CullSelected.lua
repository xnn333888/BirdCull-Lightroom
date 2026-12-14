-- BirdCull Lightroom Classic Plugin: clean settings dialog + native in-LrC floating monitor window

local LrApplication = import 'LrApplication'
local LrBinding = import 'LrBinding'
local LrColor = import 'LrColor'
local LrDialogs = import 'LrDialogs'
local LrFileUtils = import 'LrFileUtils'
local LrFunctionContext = import 'LrFunctionContext'
local LrHttp = import 'LrHttp'
local LrLogger = import 'LrLogger'
local LrPathUtils = import 'LrPathUtils'
local LrPrefs = import 'LrPrefs'
local LrProgressScope = import 'LrProgressScope'
local LrTasks = import 'LrTasks'
local LrView = import 'LrView'

local logger = LrLogger('BirdCull')
logger:enable('logfile')

local Json = require 'Json'
local KeywordHelper = require 'KeywordHelper'

local DEFAULT_SERVER_URL = 'http://127.0.0.1:8765'

-- Deep AI review exists on Apple Silicon Macs (MLX) and in the Windows NVIDIA
-- edition, which installs llama-server into %LOCALAPPDATA%\BirdCull\llama.
-- Elsewhere the option is not offered at all.
local function deepReviewAvailable()
    if MAC_ENV then
        return true
    end
    if WIN_ENV then
        local localAppData = os.getenv('LOCALAPPDATA') or ''
        return localAppData ~= '' and LrFileUtils.exists(localAppData .. '\\BirdCull\\llama\\llama-server.exe') == 'file'
    end
    return false
end

local function getPrefs()
    local prefs = LrPrefs.prefsForPlugin()
    if not prefs.serverUrl or prefs.serverUrl == '' then
        prefs.serverUrl = DEFAULT_SERVER_URL
    end
    -- Migrate old 'full'/'fast' defaults to new fast all-in-one 'standard' mode
    if not prefs.mode or prefs.mode == 'full' or prefs.mode == 'fast' then
        prefs.mode = 'standard'
    end
    if not prefs.vlmModel then prefs.vlmModel = 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit' end
    if prefs.burstGapSeconds == nil then prefs.burstGapSeconds = 3.0 end
    if prefs.burstTopK == nil then prefs.burstTopK = 1 end
    if prefs.preferFrontFacing == nil then prefs.preferFrontFacing = true end
    if prefs.applyRating == nil then prefs.applyRating = true end
    if prefs.applyPickFlag == nil then prefs.applyPickFlag = true end
    if prefs.applyKeywords == nil then prefs.applyKeywords = true end
    if prefs.writeXmp == nil then prefs.writeXmp = false end
    if prefs.identifySpecies == nil then prefs.identifySpecies = true end
    return prefs
end

local function showConfigDialog(photoCount, prefs)
    local confirmed = false
    local cfg = {}

    LrFunctionContext.callWithContext('BirdCullDialog', function(context)
        local f = LrView.osFactory()
        local props = LrBinding.makePropertyTable(context)

        local deepOk = deepReviewAvailable()
        props.mode = tostring(prefs.mode or 'standard')
        if props.mode == 'deep' and not deepOk then
            props.mode = 'standard'
        end
        local modeItems = {
            { title = '标准高速筛片（推荐 · 鸟眼锐度 + 正面朝向 + 飞版 + 背景虚化 + 连拍优选）', value = 'standard' },
            { title = '精细筛片（更准 · 多尺度找小鸟 + 原图分辨率比鸟眼锐度，约慢 3～5 倍）', value = 'precise' },
        }
        if deepOk then
            table.insert(modeItems, {
                title = WIN_ENV
                    and '深度 AI 精评（NVIDIA 显卡跑本地大模型写细评，首次需下载约 6 GB，建议 30 张以内决赛片）'
                    or '深度 AI 精评（加跑本地大模型写细评，较慢，仅建议用于 30 张以内决赛片）',
                value = 'deep',
            })
        end
        props.vlmModel = tostring(prefs.vlmModel or 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit')
        props.burstGapSeconds = tostring(prefs.burstGapSeconds or 3.0)
        props.burstTopK = tostring(prefs.burstTopK or 1)
        props.preferFrontFacing = prefs.preferFrontFacing ~= false
        props.applyRating = prefs.applyRating ~= false
        props.applyPickFlag = prefs.applyPickFlag ~= false
        props.applyKeywords = prefs.applyKeywords ~= false
        props.writeXmp = prefs.writeXmp == true
        props.identifySpecies = prefs.identifySpecies ~= false

        local estStandardMin = math.max(0.1, (photoCount * 0.25) / 60.0)
        local estHint = string.format('已选中 %d 张照片 · 标准高速模式预计约 %.1f 分钟（全程离线，不改原片）', photoCount, estStandardMin)

        local contents = f:column {
            bind_to_object = props,
            spacing = f:control_spacing(),

            f:static_text {
                title = estHint,
                font = '<system/bold>',
            },

            f:group_box {
                title = '筛片模式',
                fill_horizontal = 1,
                spacing = f:control_spacing(),

                f:row {
                    f:static_text { title = '分析引擎:', width = 95, alignment = 'right' },
                    f:popup_menu {
                        value = LrView.bind 'mode',
                        items = modeItems,
                    },
                },
                f:row {
                    f:static_text { title = '识别鸟种:', width = 95, alignment = 'right' },
                    f:checkbox {
                        title = '识别鸟种（中国鸟类名录，离线）并写入「鸟类筛片 > 鸟种」关键词',
                        value = LrView.bind 'identifySpecies',
                    },
                },
                f:row {
                    f:static_text { title = '正面朝向加权:', width = 95, alignment = 'right' },
                    f:checkbox {
                        title = '优先推荐正面面对镜头、双眼清晰可见的照片',
                        value = LrView.bind 'preferFrontFacing',
                    },
                },
            },

            f:group_box {
                title = '连拍优选',
                fill_horizontal = 1,
                spacing = f:control_spacing(),
                f:row {
                    f:static_text { title = '连拍间隔(秒):', width = 95, alignment = 'right' },
                    f:edit_field { value = LrView.bind 'burstGapSeconds', width_in_chars = 5 },
                    f:static_text { title = '每组连拍标为「留用」张数:', alignment = 'right' },
                    f:edit_field { value = LrView.bind 'burstTopK', width_in_chars = 4 },
                },
            },

            f:group_box {
                title = '写回 Lightroom 标记',
                fill_horizontal = 1,
                spacing = f:control_spacing(),
                f:checkbox { title = '写入星级评分（0–5 星）及右侧 BirdCull 评分/理由面板', value = LrView.bind 'applyRating' },
                f:checkbox { title = '写入留用 / 排除旗标（Pick / Reject）', value = LrView.bind 'applyPickFlag' },
                f:checkbox { title = '写入中文层级关键词（鸟类筛片 > 清晰度 / 朝向 / 姿态 / 连拍）', value = LrView.bind 'applyKeywords' },
                f:checkbox { title = '同时生成 .xmp 伴随文件（可选）', value = LrView.bind 'writeXmp' },
            },
        }

        local result = LrDialogs.presentModalDialog {
            title = 'BirdCull 鸟类智能筛片',
            contents = contents,
            actionVerb = '开始筛片',
            cancelVerb = '取消',
        }

        if result == 'ok' then
            confirmed = true
            prefs.mode = props.mode
            prefs.burstGapSeconds = tonumber(props.burstGapSeconds) or 3.0
            prefs.burstTopK = math.max(1, math.floor(tonumber(props.burstTopK) or 1))
            prefs.preferFrontFacing = props.preferFrontFacing
            prefs.applyRating = props.applyRating
            prefs.applyPickFlag = props.applyPickFlag
            prefs.applyKeywords = props.applyKeywords
            prefs.writeXmp = props.writeXmp
            prefs.identifySpecies = props.identifySpecies

            cfg = {
                serverUrl = (prefs.serverUrl or DEFAULT_SERVER_URL):gsub('/+$', ''),
                mode = props.mode,
                vlm_model = prefs.vlmModel,
                burst_gap_seconds = prefs.burstGapSeconds,
                burst_top_k = prefs.burstTopK,
                prefer_front_facing = props.preferFrontFacing,
                applyRating = props.applyRating,
                applyPickFlag = props.applyPickFlag,
                applyKeywords = props.applyKeywords,
                write_xmp = props.writeXmp,
                identify_species = props.identifySpecies,
            }
        end
    end)

    return confirmed, cfg
end

local function formatSpecies(item)
    if not item.species_zh or item.species_zh == '' then
        return ''
    end
    local species = string.format('%s (%.0f%%)', item.species_zh, (tonumber(item.species_confidence) or 0) * 100)
    local alts = item.species_candidates or {}
    if #alts > 1 then
        species = species .. ' · 次选：' .. table.concat(alts, '，', 2)
    end
    return species
end

local function effectiveAngle(item)
    local s2 = item.stage2 or {}
    local s1 = item.stage1 or {}
    if s2.evaluated and s2.head_angle and s2.head_angle ~= '未评估' then
        return s2.head_angle
    end
    return s1.head_angle_fast or '未评估'
end

local function effectivePose(item)
    local s2 = item.stage2 or {}
    local s1 = item.stage1 or {}
    if s2.evaluated and s2.pose and s2.pose ~= '未评估' then
        return s2.pose
    end
    if not s1.bird_detected then return '未评估' end
    return s1.is_flying and '飞版展翅' or '停栖'
end

local function applyResultsToCatalog(catalog, photoByPath, results, cfg, onProgress)
    local kwCache = {}
    local pickedCount, rejectedCount, errorCount = 0, 0, 0
    local total = #results
    local chunkSize = 250

    for startIdx = 1, total, chunkSize do
        local endIdx = math.min(total, startIdx + chunkSize - 1)
        if onProgress then
            onProgress(startIdx - 1, total)
        end

        catalog:withWriteAccessDo('BirdCull 写入鸟类筛片结果', function()
            for idx = startIdx, endIdx do
                local item = results[idx]
                local photo = photoByPath[item.path]
                if photo then
                    if item.error and item.error ~= '' then
                        errorCount = errorCount + 1
                    else
                        if cfg.applyRating then
                            -- LrC SDK only accepts 1..5 or nil (for 0 stars); passing 0 throws "Invalid rating: 0"
                            local rNum = tonumber(item.rating)
                            local lrRating = (rNum and rNum >= 1 and rNum <= 5) and math.floor(rNum) or nil
                            LrTasks.pcall(function() photo:setRawMetadata('rating', lrRating) end)

                            LrTasks.pcall(function()
                                local s1 = item.stage1 or {}
                                photo:setPropertyForPlugin(_PLUGIN, 'bc_score', string.format('%.1f', item.overall_score or 0))
                                photo:setPropertyForPlugin(_PLUGIN, 'bc_sharpness',
                                    string.format('%s (%.0f)', tostring(s1.sharpness_tier or ''), s1.head_sharpness or 0))
                                photo:setPropertyForPlugin(_PLUGIN, 'bc_angle', tostring(effectiveAngle(item)))
                                photo:setPropertyForPlugin(_PLUGIN, 'bc_pose', tostring(effectivePose(item)))
                                photo:setPropertyForPlugin(_PLUGIN, 'bc_burst',
                                    string.format('%s (#%d/%d)', tostring(item.burst_id or ''), item.burst_rank or 1, item.burst_size or 1))
                                photo:setPropertyForPlugin(_PLUGIN, 'bc_summary',
                                    tostring((item.decision_reason and item.decision_reason ~= '') and item.decision_reason or item.summary or ''))
                            end)
                        end

                        -- Species is written whether or not the rating/panel option is on,
                        -- so turning off star ratings does not hide the species result.
                        if cfg.identify_species then
                            LrTasks.pcall(function()
                                photo:setPropertyForPlugin(_PLUGIN, 'bc_species', formatSpecies(item))
                            end)
                        end

                        if cfg.applyPickFlag and item.pick_status ~= nil then
                            local pVal = tonumber(item.pick_status)
                            if pVal == 1 or pVal == 0 or pVal == -1 then
                                LrTasks.pcall(function() photo:setRawMetadata('pickStatus', pVal) end)
                            end
                            if pVal == 1 then
                                pickedCount = pickedCount + 1
                            elseif pVal == -1 then
                                rejectedCount = rejectedCount + 1
                            end
                        end

                        if cfg.applyKeywords and item.keywords then
                            KeywordHelper.applyKeywords(catalog, photo, item.keywords, kwCache)
                        end
                    end
                end
            end
        end, { timeout = 60 })

        LrTasks.yield()
    end

    if onProgress then
        onProgress(total, total)
    end
    return pickedCount, rejectedCount, errorCount
end

local function formatStars(n)
    local count = math.max(0, math.min(5, tonumber(n) or 0))
    return string.rep('★', count) .. string.rep('☆', 5 - count)
end

local function buildFinalLogText(results, filterMode)
    local sorted = {}
    for _, r in ipairs(results) do
        table.insert(sorted, r)
    end
    table.sort(sorted, function(a, b)
        local sa = tonumber(a.overall_score) or 0
        local sb = tonumber(b.overall_score) or 0
        if sa ~= sb then return sa > sb end
        local sha = (a.stage1 and tonumber(a.stage1.head_sharpness)) or 0
        local shb = (b.stage1 and tonumber(b.stage1.head_sharpness)) or 0
        return sha > shb
    end)

    local lines = {}
    for _, r in ipairs(sorted) do
        local keep = true
        if filterMode == 'pick' then
            keep = (r.pick_status == 1)
        elseif filterMode == 'drop' then
            keep = (r.pick_status ~= 1)
        end
        if keep then
            local tag = (r.pick_status == 1) and '【留用】' or ((r.pick_status == -1) and '【排除】' or '【次优】')
            local reason = (r.decision_reason and r.decision_reason ~= '') and r.decision_reason or (r.summary or r.error or '')
            table.insert(lines, string.format(
                '%s %s  %s (%.1f分)\n    %s',
                tag,
                formatStars(r.rating),
                tostring(r.filename or ''),
                tonumber(r.overall_score) or 0,
                tostring(reason)
            ))
        end
    end
    if #lines == 0 then
        return '（当前筛选分类下暂无照片）'
    end
    return table.concat(lines, '\n\n')
end

local LIVE_LOG_ROWS = 60

local function buildLiveLogText(partialResults)
    local lines = {}
    -- Show newest processed photo first so the user always sees live progress without scrolling
    local count = #partialResults
    local startIdx = math.max(1, count - LIVE_LOG_ROWS + 1)
    for i = count, startIdx, -1 do
        local r = partialResults[i]
        local tag = (r.pick_status == -1) and '【排除】' or '【已扫】'
        local reason = (r.decision_reason and r.decision_reason ~= '') and r.decision_reason or '已完成检测'
        table.insert(lines, string.format('%s %s — %s', tag, tostring(r.filename or ''), tostring(reason)))
    end
    if #lines == 0 then
        return '正在预热本地 AI 引擎并读取首批照片...'
    end
    return table.concat(lines, '\n')
end

local function tryWakeLocalEngine()
    if MAC_ENV then
        local home = LrPathUtils.getStandardFilePath('home') or ''
        local launcher = LrPathUtils.child(LrPathUtils.child(LrPathUtils.child(LrPathUtils.child(home, 'Library'), 'Application Support'), 'BirdCull'), 'OpenBirdCull')
        if LrFileUtils.exists(launcher) then
            LrTasks.pcall(function()
                LrTasks.execute(string.format('"%s" --check-only >/dev/null 2>&1', launcher))
            end)
            return true
        end
    elseif WIN_ENV then
        local localAppData = os.getenv('LOCALAPPDATA') or ''
        if localAppData ~= '' then
            local script = localAppData .. '\\BirdCull\\OpenBirdCull.ps1'
            if LrFileUtils.exists(script) then
                LrTasks.pcall(function()
                    LrTasks.execute(string.format(
                        'powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%s" -Background',
                        script
                    ))
                end)
                return true
            end
        end
    end
    return false
end

local function checkHealth(serverUrl)
    local healthBody = LrHttp.get(serverUrl .. '/health', {}, 4)
    local healthOk, health = pcall(Json.decode, healthBody or '')
    if healthOk and type(health) == 'table' and health.ok then
        return health
    end
    return nil
end

local function runCullWorkflow()
    local catalog = LrApplication.activeCatalog()
    local selectedPhotos = catalog:getTargetPhotos()

    if not selectedPhotos or #selectedPhotos == 0 then
        LrDialogs.message('BirdCull', '请先在图库中选中至少一张照片。', 'info')
        return
    end

    local prefs = getPrefs()
    local confirmed, cfg = showConfigDialog(#selectedPhotos, prefs)
    if not confirmed then
        return
    end

    -- Silent health check; if background AI engine is asleep, wake it automatically without opening a browser
    local health = checkHealth(cfg.serverUrl)
    if not health and tryWakeLocalEngine() then
        health = checkHealth(cfg.serverUrl)
    end
    if not health then
        LrDialogs.message(
            'BirdCull 后台引擎未就绪',
            '未检测到本地 AI 后台服务，请确认已运行过 BirdCull 初始化程序（Mac 请从「应用程序」打开一次 BirdCull），再重试。',
            'warning'
        )
        return
    end

    if health.yolo_ready == false then
        LrDialogs.message('BirdCull 模型未就绪', '请重新运行 BirdCull 安装程序下载模型。', 'warning')
        return
    end
    if cfg.identify_species and health.species_ready == false then
        local choice = LrDialogs.confirm(
            'BirdCull 鸟种识别模型未安装',
            '本机没有找到鸟种识别模型，这次筛片将跳过鸟种识别（其余筛片照常进行）。\n\n'
                .. '请重新运行 BirdCull 安装程序以补齐模型。',
            '继续筛片（不识别鸟种）',
            '取消'
        )
        if choice ~= 'ok' then
            return
        end
        cfg.identify_species = false
    end
    if health.deep_supported == false and (cfg.mode == 'deep' or cfg.mode == 'full') then
        LrDialogs.message('BirdCull', '这个版本不含深度 AI 精评（需要 Apple 芯片的 Mac，或 Windows NVIDIA 显卡版），请选择标准或精细筛片。', 'info')
        return
    end

    local paths = {}
    local photoByPath = {}
    local missingCount = 0
    for _, photo in ipairs(selectedPhotos) do
        local p = photo:getRawMetadata('path')
        if p and LrFileUtils.exists(p) then
            table.insert(paths, p)
            photoByPath[p] = photo
        else
            missingCount = missingCount + 1
        end
    end

    if #paths == 0 then
        LrDialogs.message('BirdCull', '选中的照片均无法在本地磁盘找到（请确认外置硬盘已挂载）。', 'warning')
        return
    end

    local reqPayload = Json.encode({
        paths = paths,
        config = {
            mode = cfg.mode,
            vlm_model = cfg.vlm_model,
            burst_gap_seconds = cfg.burst_gap_seconds,
            burst_top_k = cfg.burst_top_k,
            prefer_front_facing = cfg.prefer_front_facing,
            write_xmp = cfg.write_xmp,
            identify_species = cfg.identify_species,
        },
    })

    local createBody = LrHttp.post(
        cfg.serverUrl .. '/jobs',
        reqPayload,
        { { field = 'Content-Type', value = 'application/json; charset=utf-8' } },
        'POST',
        30
    )

    if not createBody then
        LrDialogs.message('BirdCull', '提交筛片任务失败，请稍后重试。', 'critical')
        return
    end

    local createData = Json.decode(createBody)
    if not createData or not createData.job_id then
        LrDialogs.message('BirdCull', '引擎返回异常：' .. tostring(createBody), 'critical')
        return
    end

    local jobId = createData.job_id

    -- Open a native Lightroom Classic floating window that updates live while culling runs
    LrFunctionContext.callWithContext('BirdCullFloatingMonitor', function(context)
        local f = LrView.osFactory()
        local mProps = LrBinding.makePropertyTable(context)

        mProps.statusTitle = string.format('正在启动筛片（共 %d 张照片）...', #paths)
        mProps.progressLine = '进度：0%  |  已耗时 0.0 秒'
        mProps.statsLine = '留用：0 张   |   次优未留用：0 张   |   排除：0 张'
        mProps.logText = '正在读取照片预览并运行本地鸟眼检测引擎...'
        mProps.isRunning = true
        mProps.filterMode = 'all'

        local cancelRequested = false
        local windowClosed = false
        local dialogCloseFn = nil
        local finalResults = {}

        local function refreshFinalView()
            mProps.logText = buildFinalLogText(finalResults, mProps.filterMode)
        end

        -- Background polling & catalog write-back task
        LrTasks.startAsyncTask(function()
            local progress = LrProgressScope {
                title = string.format('BirdCull 鸟类筛片 (%d 张)', #paths),
            }
            local okTask, taskErr = LrTasks.pcall(function()
                local finalData = nil
                local cancelSent = false

                while true do
                    if (cancelRequested or progress:isCanceled()) and not cancelSent then
                        cancelSent = true
                        mProps.statusTitle = '正在停止任务，等待当前照片处理完毕...'
                        LrHttp.post(cfg.serverUrl .. '/jobs/' .. jobId .. '/cancel', '{}',
                            { { field = 'Content-Type', value = 'application/json' } }, 'POST', 5)
                    end

                    -- Only fetch the newest rows for the live log; server sends full counts separately.
                    -- (Fetching every partial result on each poll grows quadratically with batch size.)
                    local pollBody = LrHttp.get(cfg.serverUrl .. '/jobs/' .. jobId .. '?tail=' .. LIVE_LOG_ROWS, {}, 15)
                    if not pollBody then
                        mProps.isRunning = false
                        mProps.statusTitle = '与本地引擎断开连接'
                        return
                    end

                    local data = Json.decode(pollBody)
                    if not data then
                        mProps.isRunning = false
                        mProps.statusTitle = '解析引擎结果失败'
                        return
                    end

                    local total = math.max(1, tonumber(data.total) or #paths)
                    local completed = tonumber(data.completed) or 0
                    local elapsed = tonumber(data.elapsed_seconds) or 0
                    local pct = math.min(100, math.floor((completed / total) * 100 + 0.5))

                    progress:setPortionComplete(completed, total)
                    progress:setCaption(tostring(data.message or '正在分析...'))

                    local etaStr = ''
                    if completed >= 2 and completed < total and elapsed > 0.2 then
                        local eta = (elapsed / completed) * (total - completed)
                        if eta >= 60 then
                            etaStr = string.format('  |  预计剩余 %.1f 分钟', eta / 60.0)
                        else
                            etaStr = string.format('  |  预计剩余 %.0f 秒', eta)
                        end
                    end

                    if data.status == 'done' or data.status == 'cancelled' then
                        finalData = data
                        break
                    elseif data.status == 'error' then
                        mProps.isRunning = false
                        mProps.statusTitle = '筛片出错：' .. tostring(data.error or data.message)
                        return
                    end

                    local curName = (data.current_photo_name and data.current_photo_name ~= '') and data.current_photo_name or '准备中'
                    local phaseTxt = (data.phase == 'stage2') and '深度 AI 精评' or ((data.phase == 'species') and '识别鸟种' or '识别中')
                    mProps.statusTitle = string.format('正在%s (%d / %d)：%s', phaseTxt, completed, total, curName)
                    mProps.progressLine = string.format('进度：%d%%  |  已耗时 %.1f 秒%s', pct, elapsed, etaStr)

                    local partial = data.partial_results or {}
                    local pScanned = tonumber(data.partial_scanned)
                    local pRej = tonumber(data.partial_rejected)
                    if not pScanned or not pRej then
                        pScanned, pRej = #partial, 0
                        for _, item in ipairs(partial) do
                            if item.pick_status == -1 then pRej = pRej + 1 end
                        end
                    end
                    local pOther = math.max(0, pScanned - pRej)
                    mProps.statsLine = string.format('已扫描：%d 张   |   清晰候选：%d 张   |   初筛排除：%d 张', pScanned, pOther, pRej)
                    mProps.logText = buildLiveLogText(partial)

                    LrTasks.sleep(0.45)
                end

                progress:setCaption('正在将星级、旗标、关键词和理由写入 Lightroom 目录...')
                mProps.statusTitle = '正在写回 Lightroom 星级、旗标与中文关键词...'
                finalResults = (finalData and finalData.results) or {}
                local pickedCount, rejectedCount, errorCount = applyResultsToCatalog(
                    catalog,
                    photoByPath,
                    finalResults,
                    cfg,
                    function(doneW, totalW)
                        mProps.progressLine = string.format('正在写入 Lightroom 目录：%d / %d 张...', doneW, totalW)
                    end
                )

                local keepCount = math.max(0, #finalResults - pickedCount - rejectedCount - errorCount)
                local totalElapsed = (finalData and tonumber(finalData.elapsed_seconds)) or 0
                local speed = (#finalResults > 0 and totalElapsed > 0) and (totalElapsed / #finalResults) or 0

                mProps.isRunning = false
                mProps.statusTitle = string.format(
                    '筛片完成！共 %d 张（耗时 %.1f 秒，平均 %.2f 秒/张）%s',
                    #finalResults,
                    totalElapsed,
                    speed,
                    (missingCount > 0) and string.format(' · 离线跳过 %d 张', missingCount) or ''
                )
                mProps.progressLine = '结果已自动写入 Lightroom 星级、旗标、关键词及右侧「BirdCull 鸟类筛片信息」面板。'
                mProps.statsLine = string.format(
                    '留用 PICK：%d 张   |   次优未留用：%d 张   |   排除 REJECT：%d 张%s',
                    pickedCount,
                    keepCount,
                    rejectedCount,
                    (errorCount > 0) and string.format('   |   失败：%d', errorCount) or ''
                )
                refreshFinalView()
            end)

            progress:done()
            if not okTask then
                logger:error('Background poll/write error: ' .. tostring(taskErr))
                mProps.isRunning = false
                mProps.statusTitle = '写入出错：' .. tostring(taskErr)
            end
        end)

        local floatingContents = f:column {
            bind_to_object = mProps,
            spacing = f:control_spacing(),
            margin = 12,

            f:static_text {
                title = LrView.bind 'statusTitle',
                font = '<system/bold>',
                width_in_chars = 72,
            },
            f:static_text {
                title = LrView.bind 'progressLine',
                text_color = LrColor(0.35, 0.35, 0.35),
                width_in_chars = 72,
            },
            f:static_text {
                title = LrView.bind 'statsLine',
                font = '<system/bold>',
                width_in_chars = 72,
            },

            f:row {
                spacing = f:control_spacing(),
                f:static_text { title = '查看明细:', alignment = 'left' },
                f:push_button {
                    title = '全部',
                    enabled = LrBinding.keyEquals('isRunning', false),
                    action = function()
                        mProps.filterMode = 'all'
                        refreshFinalView()
                    end,
                },
                f:push_button {
                    title = '只看留用 (PICK)',
                    enabled = LrBinding.keyEquals('isRunning', false),
                    action = function()
                        mProps.filterMode = 'pick'
                        refreshFinalView()
                    end,
                },
                f:push_button {
                    title = '只看不留用与排除',
                    enabled = LrBinding.keyEquals('isRunning', false),
                    action = function()
                        mProps.filterMode = 'drop'
                        refreshFinalView()
                    end,
                },
            },

            f:edit_field {
                value = LrView.bind 'logText',
                width_in_chars = 76,
                height_in_lines = 18,
                immediate = true,
            },

            f:row {
                spacing = f:control_spacing(),
                f:push_button {
                    title = '停止筛片',
                    enabled = LrBinding.keyEquals('isRunning', true),
                    action = function()
                        cancelRequested = true
                    end,
                },
                f:spacer { fill_horizontal = 1 },
                f:push_button {
                    title = '关闭窗口',
                    action = function()
                        if dialogCloseFn then
                            dialogCloseFn()
                        end
                    end,
                },
            },
        }

        LrDialogs.presentFloatingDialog(_PLUGIN, {
            title = 'BirdCull 鸟类智能筛片 — 实时监控与留用理由',
            contents = floatingContents,
            blockTask = true,
            onShow = function(funcs)
                dialogCloseFn = funcs.close
                if funcs.toFront then funcs.toFront() end
            end,
            windowWillClose = function()
                windowClosed = true
            end,
        })
    end)
end

LrTasks.startAsyncTask(function()
    local ok, err = LrTasks.pcall(runCullWorkflow)
    if not ok then
        logger:error('CullSelected error: ' .. tostring(err))
        LrDialogs.message('BirdCull 运行出错', '错误详情：\n' .. tostring(err), 'critical')
    end
end)
