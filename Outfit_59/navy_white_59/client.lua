local modelID = 59
local txd
local imported = false
local function cleanup()
    if imported then engineRestoreModel(modelID); imported = false end
    if isElement(txd) then destroyElement(txd) end
    txd = nil
end
addEventHandler("onClientResourceStart", resourceRoot, function()
    txd = engineLoadTXD("omyri.txd")
    if not txd then outputDebugString("navy_white_59: TXD load failed", 1); return end
    if not engineImportTXD(txd, modelID) then
        outputDebugString("navy_white_59: TXD import failed", 1)
        cleanup()
        return
    end
    imported = true
end)
addEventHandler("onClientResourceStop", resourceRoot, cleanup)
