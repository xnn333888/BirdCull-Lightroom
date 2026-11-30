-- Quick health check menu item for BirdCull local server

local LrDialogs = import 'LrDialogs'
local LrHttp = import 'LrHttp'
local LrLogger = import 'LrLogger'
local LrPrefs = import 'LrPrefs'
local LrTasks = import 'LrTasks'

local logger = LrLogger('BirdCull')
logger:enable('logfile')

local Json = require 'Json'

LrTasks.startAsyncTask(function()
    local ok, err = LrTasks.pcall(function()
        local prefs = LrPrefs.prefsForPlugin()
        local baseUrl = (prefs.serverUrl and prefs.serverUrl ~= '') and prefs.serverUrl or 'http://127.0.0.1:8765'
        baseUrl = baseUrl:gsub('/+$', '')

        local body, hdrs = LrHttp.get(baseUrl .. '/health', {}, 5)
        if not body then
            local detail = (hdrs and hdrs.error and hdrs.error.name) and ('\n原因: ' .. tostring(hdrs.error.name)) or ''
            LrDialogs.message(
                'BirdCull 本地 AI 服务未启动',
                '连接失败：' .. baseUrl .. detail .. '\n\n请确认已开启后台自启服务，或双击项目目录中的「启动BirdCull服务.command」。',
                'warning'
            )
            return
        end

        local data, parseErr = Json.decode(body)
        if data and data.ok then
            local msg = string.format(
                '地址: %s\nYOLO11 鸟类分割: %s\nCUB-200 鸟眼关键点: %s\n本地 VLM 模型: %s\n当前模型常驻状态: %s',
                baseUrl,
                data.yolo_ready and '已就绪' or '未下载',
                data.keypoint_ready and '已就绪' or '未下载（自动降级）',
                tostring(data.default_vlm or 'Qwen2.5-VL-7B-Instruct-4bit'),
                data.models_loaded and '已加载（随时高速推理）' or '空闲休眠（省内存，筛片时自动加载）'
            )
            LrDialogs.message('BirdCull 本地服务运行正常', msg, 'info')
        else
            LrDialogs.message('BirdCull 服务状态异常', tostring(parseErr or body), 'warning')
        end
    end)

    if not ok then
        logger:error('CheckServer error: ' .. tostring(err))
        LrDialogs.message('BirdCull 检查服务出错', tostring(err), 'critical')
    end
end)
