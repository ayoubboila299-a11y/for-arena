-- This resource replaces skin ID 7 for all clients while it is running.
local modelID = 7
addEventHandler("onClientResourceStart", resourceRoot, function()
    local txd = engineLoadTXD("OMOST.txd")
    if not txd or not engineImportTXD(txd, modelID) then
        outputDebugString("Urban skin: failed to load or import TXD", 1)
        return
    end
    local dff = engineLoadDFF("OMOST.dff")
    if not dff or not engineReplaceModel(dff, modelID) then
        outputDebugString("Urban skin: failed to load or replace DFF", 1)
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    engineRestoreModel(modelID)
end)
